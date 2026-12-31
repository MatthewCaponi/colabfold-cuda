// gin90.cuh - kernels and launchers; types and device helpers: gin90_dev.cuh
#pragma once
#include "gin90_dev.cuh"
// gin90.cuh - the grid attention's input projection on Hopper (sm_90a), gridInK's contract (fusedtriangle.cuh) at 128 channels for a
// bf16 pair: out[row][512] = LN(pair row) Wq (q, k, v, gate; qb on the gate quarter) for the window's rows, f16, and - with `bias` - the
// pair bias LN(pair) Wb times log2 e into the flash kernel's [h][i][stride] layout. Persistent blocks of two warpgroups, 64 rows each:
// a 128-row tile LayerNormed into a shared f16 tile (the K-major A operand; the column direction's rows read transposed where they
// lie), the whole weight resident in shared memory (K-major, 128 KB, loaded once by TMA), four wgmma products of 128 columns a
// tile (m64n128k16, both operands in shared memory), each staged and stored as whole 16-byte pieces.

namespace gin90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_GIN90 1
#else
#define LF_GIN90 0
#endif
#define GIN90_DEVI __device__ __forceinline__

// K8 (with fl90::GATE_OUT, an FP8 form): the keys' block written e4m3 at x4, a byte a channel in the first half of its quarter -
// half the bytes of that block through memory here and in flash90, whose scores take them by an e4m3 product
// Q8 (with K8): the queries' block too, e4m3 of q x p.q8s - the attention's own scale over four, so flash90 loads the bytes
// straight into its Q fragments (no bias on the pair attention's queries)
template <int RW, int NB, bool K8 = false, bool Q8 = false>
__global__ void __launch_bounds__(128 * RW, 1) gin90K(const __grid_constant__ Params p) {
#if LF_GIN90
  using namespace tr90;      // (its PTX helpers: barriers, TMA, the wgmma fences, the swizzle and the packs)
  using L = Lay<RW, NB, K8, Q8>;
  constexpr int BM = L::BM, NTHR = L::NTHR, XS = L::XS, WS = L::WS, X_B = L::X_B, W_B = L::W_B, YS_B = L::YS_B, YS_WG = L::YS_WG;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);   // (opus: pointer arithmetic keeps it SHARED - through uintptr_t every plain access was a generic LD/ST)
  uint8_t* sX = smem;                 // [2 slabs][BM rows][128 B] f16, swizzled rows
  uint8_t* sW = sX + X_B;             // [2 k-chunks][128 NB n][128 B]
  uint8_t* sWb = sW + W_B;            // [2 k-chunks][16 n][128 B]
  uint8_t* sY = sWb + WB_B;           // [128 rows][256 B]: a block's 128 columns, staged
  float* sG = reinterpret_cast<float*>(sY + YS_B);
  float* sB = sG + gin90::C;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(sB + gin90::C);
  const int tid = threadIdx.x, cw = tid >> 7, wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid < gin90::C) { sG[tid] = p.gamma[tid]; sB[tid] = p.beta[tid]; }
  if (tid == 0) {
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, W_B + (p.bias ? WB_B : 0));
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int b = 0; b < NB; ++b) tma3(su(sW) + kc * WS + b * 16384, &p.mw, wBar, 64 * kc, 128 * b);
      if (p.bias) tma3(su(sWb) + kc * 2048, &p.mwb, wBar, 64 * kc, 0);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const uint32_t sXu = su(sX);
  const uint64_t dxa = desc(sXu + (uint32_t)(__shfl_sync(~0u, cw, 0) * 8192)), dw = desc(su(sW)), dwb = desc(su(sWb));
  const int l16 = lane & 15, half_ = lane >> 4;
  const unsigned n = (unsigned)p.n;
  // a tile's raw rows are loaded a whole tile ahead (held in registers under the products): their HBM latency was the block's chain
  uint4 raw[8];
  auto loadRaw = [&](int t) {
    const size_t wg0_ = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM + 64 * cw;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const size_t qq = wg0_ + 16 * wiw + 2 * u + half_;
      size_t src = p.q0 + qq;
      if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
      raw[u] = qq < p.rows ? *reinterpret_cast<const uint4*>(p.pair + src * gin90::C + 8 * l16) : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  loadRaw(0);
  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) barSync(1 + cw);
    // ---- LayerNorm of this warp's 16 rows, two a pass (a half-warp a row, 8 channels a lane)
    {
      // (the scale and offset read here, a tile at a time, and dead before the products: held across them they were 16 of the 255
      // registers a thread, and the two accumulators' worth of products spilled)
      float gm[8], bt[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * l16 + e]; bt[e] = sB[8 * l16 + e]; }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint4 x = raw[u];
        float v[8] = {zs::lo(x.x), zs::hi(x.x), zs::lo(x.y), zs::hi(x.y), zs::lo(x.z), zs::hi(x.z), zs::lo(x.w), zs::hi(x.w)};
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) s += v[e];
#pragma unroll
        for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        const float mean = s * (1.f / gin90::C);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float r = rsqrtf(ss * (1.f / gin90::C) + 1e-5f);
        uint4 h;
        h.x = packH(fmaf((v[0] - mean) * r, gm[0], bt[0]), fmaf((v[1] - mean) * r, gm[1], bt[1]));
        h.y = packH(fmaf((v[2] - mean) * r, gm[2], bt[2]), fmaf((v[3] - mean) * r, gm[3], bt[3]));
        h.z = packH(fmaf((v[4] - mean) * r, gm[4], bt[4]), fmaf((v[5] - mean) * r, gm[5], bt[5]));
        h.w = packH(fmaf((v[6] - mean) * r, gm[6], bt[6]), fmaf((v[7] - mean) * r, gm[7], bt[7]));
        const uint32_t trow = 64 * cw + 16 * wiw + 2 * u + half_;
        *reinterpret_cast<uint4*>(sX + (l16 >> 3) * XS + swz(trow, (uint32_t)((l16 & 7) * 16))) = h;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (t == 0) barWait(wBar, 0);
    // this thread's two rows: g and g + 8 of the warp's 16
    const size_t rA = wg0 + 16 * wiw + g, rB = rA + 8;
    if (t + 1 < nIter) loadRaw(t + 1);
    float ab[8];
    auto storeBias = [&]() {
      wgWait0();
      fenceF(ab);
#pragma unroll
      for (int rr = 0; rr < 2; ++rr) {
        const size_t row = rr ? rB : rA;
        if (row >= p.rows) continue;
        const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
        const unsigned a = p.tr ? qb_ : qa, b = p.tr ? qa : qb_;
        const size_t i = p.swap ? b : a, jj = p.swap ? a : b;
#pragma unroll
        for (int nb = 0; nb < 2; ++nb) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int h = 8 * nb + 2 * q + e;
            if (h < p.heads) p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(LOG2E * ab[4 * nb + 2 * rr + e]);
          }
        }
      }
    };
    // ---- q, k, v and gate, 128 columns a product, two in flight: one's staging and stores run under the next one's MMAs
    //      (a tile wholly outside the window: none)
    if (row0 < p.wRows) {
      float accA[64], accB[64];
      auto epi = [&](int blk, float (&acc)[64]) {
        fenceF(acc);
        // staged under 128B swizzle and stored by TMA; for NB==3 && K8 && Q8, all 3 outputs fit non-overlapping in 32 KB/WG
        // (8 KB Q8 + 8 KB K8 + 16 KB V), so only wait_group.read 2 is needed instead of read 0
        uint8_t* Ys;
        if constexpr (NB == 3 && K8 && Q8) {
          Ys = sY + cw * YS_WG + (blk == 0 ? 0 : blk == 1 ? 8192 : 16384);
          if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 2;\n" ::: "memory");
        } else {
          Ys = sY + cw * YS_WG;
          if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        }
        barSync(1 + cw);
        const bool gate = p.qb && blk == 3;
        const int rl = 16 * wiw + g;
        if (K8 && (blk == 1 || (Q8 && blk == 0))) {
          const float sc8 = blk ? 4.f : p.q8s;
          const uint32_t sw = (uint32_t)(rl & 7);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = (((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q;
            const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb], sc8 * acc[4 * nb + 1])), e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
            *reinterpret_cast<uint16_t*>(Ys + rl * 128 + off) = *reinterpret_cast<const uint16_t*>(&e0);
            *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 128 + off) = *reinterpret_cast<const uint16_t*>(&e1);
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (wiw == 0 && lane == 0) {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(256 * blk), "r"((int)wg0), "r"(0) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
          return;
        }
        const float vs = blk == 2 ? p.vs : 1.f;
        const bool qh = blk == 0 && p.qhs > 0.f;   // (QH: the queries rounded to f16, then times the attention's scale and rounded again - flash90's own arithmetic)
        auto qhw = [&](uint32_t w) -> uint32_t { if (qh) { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w)); w = packH(f.x * p.qhs, f.y * p.qhs); } return w; };
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const int c = 8 * nb + 2 * q;
          float b0 = 0.f, b1 = 0.f;
          if (gate) { const float2 bv = *reinterpret_cast<const float2*>(p.qb + 384 + c); b0 = bv.x; b1 = bv.y; }
          const uint32_t off = (uint32_t)(nb >> 3) * 8192u + ((uint32_t)((nb & 7) ^ (rl & 7)) << 4) + 4u * q;
          *reinterpret_cast<uint32_t*>(Ys + off + rl * 128) = qhw(packH(vs * acc[4 * nb] + b0, vs * acc[4 * nb + 1] + b1));
          *reinterpret_cast<uint32_t*>(Ys + off + (rl + 8) * 128) = qhw(packH(vs * acc[4 * nb + 2] + b0, vs * acc[4 * nb + 3] + b1));
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (wiw == 0 && lane == 0) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mo), "r"(su(Ys)), "r"(blk * 128), "r"((int)wg0), "r"(0) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mo), "r"(su(Ys) + 8192u), "r"(blk * 128 + 64), "r"((int)wg0), "r"(0) : "memory");
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
      };
      wgFence();
      chain<0, XS, WS>(accA, dxa, dw); wgCommit();
      chain<1, XS, WS>(accB, dxa, dw); wgCommit();
      wgWait1();
      epi(0, accA);
      wgFence();
      chain<2, XS, WS>(accA, dxa, dw); wgCommit();
      wgWait1();
      epi(1, accB);
      if constexpr (NB == 3) {
        if (p.bias) {
          wgFence();
          chainB<XS>(ab, dxa, dwb); wgCommit();
          wgWait1();
          epi(2, accA);
          storeBias();
        } else {
          wgWait0();
          epi(2, accA);
        }
      } else {
        wgFence();
        chain<3, XS, WS>(accB, dxa, dw); wgCommit();
        wgWait1();
        epi(2, accA);
        if (p.bias) {
          wgFence();
          chainB<XS>(ab, dxa, dwb); wgCommit();
          wgWait1();
          epi(3, accB);
          storeBias();
        } else {
          wgWait0();
          epi(3, accB);
        }
      }
    } else if (p.bias) {
      wgFence();
      chainB<XS>(ab, dxa, dwb); wgCommit();
      storeBias();
    }
  }
  if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

// where it runs: a compute capability 9.0 card in a build that holds the kernel, a bf16 pair, f16 k and v, enough rows to fill the
// persistent blocks
inline bool run(bool pair16, const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, const float* qb, half* out,
                int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, bool swap, uint8_t* kv8,
                uint8_t* vt8, size_t wlo, size_t whi) {
  static const bool hopper = hopperKernels();
  // (the window from its first row: the stores' row coordinate is the row itself, clipped past the window by the map)
  if (!hopper || !pair16 || kv8 || vt8 || wlo != 0 || rows < (size_t)h90Min() * h90Min() || heads > 16 || (q0 + rows) >> 32) return false;
  Params p;
  p.mw = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wq, C, NQ, wRound16(16)), { (uint64_t)C, (uint64_t)NQ, 1 }, { (uint64_t)C * 2, (uint64_t)NQ * C * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  if (bias) p.mwb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wb, C, 16, wRound16(16)), { (uint64_t)C, 16, 1 }, { (uint64_t)C * 2, (uint64_t)16 * C * 2 },
                               { 64, 16, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  else p.mwb = p.mw;
  const size_t wRows = whi < rows ? whi : rows;
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, { (uint64_t)NQ, wRows, 1 }, { (uint64_t)NQ * 2, wRows * NQ * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.pair = reinterpret_cast<const __nv_bfloat16*>(pair); p.gamma = lnScale; p.beta = lnOffset; p.qb = qb; p.out = out; p.bias = bias;
  p.q0 = q0; p.rows = rows; p.wlo = wlo; p.wRows = (whi < rows ? whi : rows) - wlo;
  p.n = n; p.heads = heads; p.stride = stride; p.tr = tr; p.swap = swap;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (fl90::GATE_OUT.want) {            // (q, k and v alone: the gate is gout90's)
    static const bool k8on = fp8TriHopper() && !(getenv("AF3_K8") && !atoi(getenv("AF3_K8")));
    fl90::GATE_OUT.k8 = k8on;
    fl90::GATE_OUT.in = true; fl90::GATE_OUT.Wq = Wq; fl90::GATE_OUT.gamma = lnScale; fl90::GATE_OUT.beta = lnOffset; fl90::GATE_OUT.qb = qb;
    const bool willQ8 = k8on && fl90::GATE_OUT.qs > 0.f;
    p.vs = fl90::pvHaccVScale(n, 4, 32, k8on, willQ8, wRows == (size_t)n * (size_t)n && q0 == 0);
    fl90::GATE_OUT.vScale = p.vs;
    using L = Lay<2, 3>;
    p.tiles = (int)((rows + L::BM - 1) / L::BM);
    static LF_TLS bool attr = false;
    if (!attr) { CK(cudaFuncSetAttribute((gin90K<2, 3>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::SMEM)); attr = true; }
    if (fl90::GATE_OUT.k8) {
      p.mo8 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, out, { (uint64_t)NQ * 2, wRows, 1 }, { (uint64_t)NQ * 2, wRows * NQ * 2 }, { 128, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
      static LF_TLS bool attr8 = false;
      if (!attr8) { CK(cudaFuncSetAttribute((gin90K<2, 3, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Lay<2, 3, true>::SMEM)); attr8 = true; }
      if (fl90::GATE_OUT.qs > 0.f) {       // (the caller's attention scale: the queries e4m3 too)
        p.q8s = 0.25f * fl90::GATE_OUT.qs; fl90::GATE_OUT.q8 = true;
        using LQ = Lay<2, 3, true, true>;
        static LF_TLS bool attrq = false;
        if (!attrq) { CK(cudaFuncSetAttribute((gin90K<2, 3, true, true>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)LQ::SMEM)); attrq = true; }
        trunkPdlLaunch<2>(gin90K<2, 3, true, true>, dim3((unsigned)std::min(p.tiles, sms)), dim3(LQ::NTHR), (size_t)LQ::SMEM, p);
        return true;
      }
      trunkPdlLaunch<2>(gin90K<2, 3, true>, dim3((unsigned)std::min(p.tiles, sms)), dim3(L::NTHR), (size_t)Lay<2, 3, true>::SMEM, p);
      return true;
    }
    if (fl90::qhOn() && fl90::GATE_OUT.qs > 0.f) { p.qhs = fl90::GATE_OUT.qs; fl90::GATE_OUT.qh = true; }   // (QH: the f16 queries at the caller's scale)
    trunkPdlLaunch<2>(gin90K<2, 3>, dim3((unsigned)std::min(p.tiles, sms)), dim3(L::NTHR), (size_t)L::SMEM, p);
    return true;
  }
  using L = Lay<2, 4>;
  p.tiles = (int)((rows + L::BM - 1) / L::BM);
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute((gin90K<2, 4>), cudaFuncAttributeMaxDynamicSharedMemorySize, (int)L::SMEM)); attr = true; }
  trunkPdlLaunch<2>(gin90K<2, 4>, dim3((unsigned)std::min(p.tiles, sms)), dim3(L::NTHR), (size_t)L::SMEM, p);
  return true;
}
}  // namespace gin90
