// ORBIT #5. Host-only planner. The kernel parameters point into private scratch.
#pragma once

struct OrbitPlan {
  const int4* tiles = nullptr;
  const int4* spans = nullptr;
  int ntiles = 0;
  int split = 0;
};

// First ns*tokens records are (absolute row, number of active rows, split flag,
// original refMask count). Remaining records are (tile row, begin, end, 0).
// The gather divides by sum(refMask), independently of its active-row mask.
inline bool orbitBuildRecords(int mode, int tokens, int dense, int q1, int ns,
                              const int* idx, const float* gm, const float* rm,
                              std::vector<int4>& rec, int& split) {
  rec.clear();
  split = 0;
  if ((mode != 1 && mode != 2) || tokens <= 0 || tokens > 65535 || dense <= 0 || dense > 32 ||
      ns != 5 || q1 <= 0 || q1 > (1 << 28) / ns || !idx || !gm || !rm) return false;
  constexpr int T = 192;
  const int count = ns * tokens;
  rec.reserve(count + (ns * q1 + T - 1) / T + 8);
  int prev = 0;
  for (int t = 0; t < tokens; ++t) {
    int first = -1, n = 0, denom = 0;
    for (int j = t * dense; j < (t + 1) * dense; ++j) {
      if ((rm[j] != 0.f && rm[j] != 1.f) || (gm[j] != 0.f && gm[j] != 1.f)) return false;
      denom += rm[j] == 1.f;
      if (rm[j] == 0.f || gm[j] == 0.f) continue;
      if (n == 0) first = idx[j];
      if (idx[j] < 0 || idx[j] >= q1 || idx[j] != first + n) return false;
      ++n;
    }
    if (!n || first < prev) return false;
    prev = first + n;
    rec.push_back(make_int4(first, n, 0, denom));
  }
  for (int k = 1; k < ns; ++k) {
    for (int t = 0; t < tokens; ++t) {
      int4 s = rec[t];
      s.x += k * q1;
      rec.push_back(s);
    }
  }
  if (mode == 1) {
    // Only tokens fully owned by this tile may be emitted. The final rows of
    // its TMA box can overlap the next tile or the next sample's padding.
    for (int i = 0; i < count;) {
      const int begin = i, m0 = rec[begin].x;
      do { ++i; } while (i < count && rec[i].x + rec[i].y <= m0 + T);
      rec.push_back(make_int4(m0, begin, i, 0));
    }
  } else {
    for (int i = 0; i < count; ++i) {
      int4& s = rec[i];
      s.z = s.x / T != (s.x + s.y - 1) / T;
      split += s.z;
    }
    int begin = 0;
    for (int m0 = 0; m0 < q1 * ns; m0 += T) {
      while (begin < count && rec[begin].x + rec[begin].y <= m0) ++begin;
      int end = begin;
      while (end < count && rec[end].x < m0 + T) ++end;
      if (begin == end) return false;  // Decline layouts with fully empty tiles.
      rec.push_back(make_int4(m0, begin, end, 0));
    }
  }
  return true;
}

#ifndef ORBIT_PLAN_HOST_TEST
inline OrbitPlan orbitPrepare(int mode, int tokens, int dense, int q1, int ns) {
  if ((mode != 1 && mode != 2) || ATOM_TOMA_OVR || SCRATCH_NS || ns != 5 ||
      tokens <= 0 || tokens > 65535 || dense <= 0 || dense > 32) return {};
  const size_t slots = (size_t)tokens * dense;
  const char *ik = "batch.queriesToTokenAtoms.indices", *mk = "batch.queriesToTokenAtoms.mask", *rk = "batch.refMask";
  if (!M.has(ik) || !M.has(mk) || !M.has(rk) || M.len(ik) < slots || M.len(mk) < slots || M.len(rk) < slots) return {};
  std::vector<int4> rec;
  int split = 0;
  if (!orbitBuildRecords(mode, tokens, dense, q1, ns, M.i(ik), M.f(mk), M.f(rk), rec, split)) return {};
  const int count = ns * tokens;
  const size_t bytes = rec.size() * sizeof(int4);
  // Same-sized jobs can have different masks. Reuse only after comparing the
  // entire validated plan, the scratch generation, storage and launch stream.
  struct Cache {
    std::vector<int4> host;
    int4* dev = nullptr;
    cudaStream_t stream = nullptr;
    uint64_t gen = 0;
    cudaEvent_t uploaded = nullptr;
  };
  static LF_TLS Cache c;
  const auto it = SCRATCH.find("orbit.aggr.plan");
  const bool hit = c.dev && c.gen == SCRATCH_RELEASES && c.stream == STREAM &&
                   it != SCRATCH.end() && it->second.first == c.dev && it->second.second >= bytes &&
                   c.host.size() == rec.size() && !std::memcmp(c.host.data(), rec.data(), bytes);
  if (!hit) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &cap));
    if (cap != cudaStreamCaptureStatusNone) return {};  // Eager step must prepare the table.
    int4* d = scratchNamed<int4>("orbit.aggr.plan", rec.size(), false);
    if (!d) return {};
    // The caller's first eager step orders this upload before the producer.
    // Protect the lifetime of the pageable upload source across job changes.
    if (c.uploaded) CK(cudaEventSynchronize(c.uploaded));
    else CK(cudaEventCreateWithFlags(&c.uploaded, cudaEventDisableTiming));
    c.host.swap(rec);
    CK(cudaMemcpyAsync(d, c.host.data(), bytes, cudaMemcpyHostToDevice, STREAM));
    CK(cudaEventRecord(c.uploaded, STREAM));
    c.dev = d;
    c.stream = STREAM;
    c.gen = SCRATCH_RELEASES;
  }
  return {c.dev + count, c.dev, (int)c.host.size() - count, split};
}
#endif
