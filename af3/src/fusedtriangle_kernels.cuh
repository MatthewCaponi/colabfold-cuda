// fusedtriangle_kernels.cuh - kernel bodies: gridInK gridInSK gridOutK gridOutPK gridOutSK lnHeadsK tileColumnsK tileTriIn3K tileTriInK triInK triOutK triOutPK triOutSK. Only their own unit includes this file.
#pragma once
#include "fusedtriangle_dev.cuh"

// W's columns [col0, col0 + cols) as cols / NC tiles of [K][NC], each contiguous: a kernel streaming NC
// columns at a time then reads one run of global memory per stage, where from W itself each 16-byte
// piece is a row (ld halves) from its neighbour's - and a cp.async write takes one shared wavefront per
// global row it touches (Nsight Compute: triIn256K's stage writes at 5.4x their ideal wavefronts).
// Tiled and swizzled (stageSw), a 1,044-token ESMFold2 trunk's three streaming kernels: triIn256K 1010 ->
// 893 ms, transitionUpK 877 -> 737, triangleOutK 736 -> 687 - the trunk 3753 -> 3463 ms, byte-identical;
// the tiling is a few microseconds a call, into scratch, so it costs no memory that persists
__global__ void tileColumnsK(const half* __restrict__ W, int K, int ld, int col0, int cols, int NC, half* __restrict__ out) {
  size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (e >= (size_t)K * cols) return;
  int c = (int)(e % NC); size_t rest = e / NC; int k = (int)(rest % K), t = (int)(rest / K);
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(W + (size_t)k * ld + col0 + t * NC + c);
}
// (the three segments in one launch: ESMFold2's trunk at 261 tokens 214.2 -> 213.05 ms against three)
__global__ void tileTriInK(const half* __restrict__ Wpg, const half* __restrict__ Wg, int C, int NC, half* __restrict__ out) {
  size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8, seg = (size_t)2 * C * C;
  if (e >= (size_t)5 * C * C) return;
  int part = e / seg < 2 ? (int)(e / seg) : 2;           // the projection's halves, then the gating linear
  size_t f = e - part * seg;
  int c = (int)(f % NC); size_t rest = f / NC; int k = (int)(rest % C), t = (int)(rest / C);
  const half* src = part < 2 ? Wpg + (size_t)k * 4 * C + part * 2 * C + t * NC + c : Wg + (size_t)k * C + t * NC + c;
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(src);
}
__global__ void tileTriIn3K(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wg,
                            int C, int NC, half* __restrict__ out) {
  size_t e = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8, seg = (size_t)2 * C * C;
  if (e >= (size_t)5 * C * C) return;
  int part = e / seg < 2 ? (int)(e / seg) : 2;
  size_t f = e - part * seg;
  int c = (int)(f % NC); size_t rest = f / NC; int k = (int)(rest % C), t = (int)(rest / C);
  const half* src = part == 0 ? Wp + (size_t)k * 2 * C + t * NC + c
                  : part == 1 ? Wgate + (size_t)k * 2 * C + t * NC + c
                              : Wg + (size_t)k * C + t * NC + c;
  *reinterpret_cast<uint4*>(out + e) = *reinterpret_cast<const uint4*>(src);
}

// TA: a and b's type - f16, or bf16 so the contraction can write a bf16 product (f16 overflows).
// BIAS: AlphaFold 2's projections carry biases, AF3's do not - `bias` is [4C, the projection | gate columns
// in Wpg's order][C, the gating linear's]; without BIAS the kernel is the one AF3 has always run
template <int C, int WARPS, class TA, bool BIAS, class PT>
__global__ void __launch_bounds__(WARPS * 32) triInK(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const half* __restrict__ Wpg,
    const half* __restrict__ Wg, TA* __restrict__ a, TA* __restrict__ b, half* __restrict__ t2, int n, int np,
    size_t cs, const float* __restrict__ bias) {
  // rows are the PADDED pair space (np x np, np a multiple of 8, which is what the contraction's
  // GEMM wants); a padding row maps to no pair and writes zeros
  const size_t pp = (size_t)np * np;
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;    // 32-bit: a 64-bit divide is ~70 instructions
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDX = C + 8, LDW = TI_NC, KS = C / 16, LDT = R + 8;
  constexpr size_t STAGE = tiStage(C);
  extern __shared__ __align__(16) unsigned char smem[];
  // Xs is dead once its rows are A fragments, so a and b's staging takes its place (the first
  // write follows the loop's first barrier, after every warp's ldmatrix): two blocks an SM at 8 warps
  static_assert(2 * 16 * (R + 8) * sizeof(TA) <= R * LDX * 2, "staging fits in Xs");
  half* Xs = (half*)smem;                                           // [R][LDX]
  TA* Ta = (TA*)Xs;                                                 // [16 channels][LDT], a then b
  TA* Tb = Ta + 16 * LDT;
  unsigned char* stages = (unsigned char*)(Xs + R * LDX);
  auto W0 = [&](int s) { return (half*)(stages + s * STAGE); };
  auto W1 = [&](int s) { return W0(s) + C * LDW; };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  // steps 0 .. C/16-1: 16 channels of a and b (projection columns 2ch.., gate columns 2C+2ch..);
  // then C/32 steps of the gating linear, 32 columns each
  // (the gating linear two tiles a step, one a stage: four of twelve steps become two, eight chains each)
  const int steps = C / 16 + C / TI_NC / 2;
  const int k0 = (int)threadIdx.x / (TI_NC / 8), c0_ = ((int)threadIdx.x % (TI_NC / 8)) * 8, sw0 = tiSw(k0, c0_);
  auto issue = [&](int j, int st) {
    half *w0 = W0(st) + sw0, *w1 = W1(st) + sw0;
    #pragma unroll
    for (int it = 0; it < (C * (TI_NC / 8) + NTH - 1) / NTH; ++it) {
      int k = k0 + it * (NTH / (TI_NC / 8)), c = c0_;
      if ((C * (TI_NC / 8)) % NTH != 0 && k >= C) break;
      int off = it * (NTH / (TI_NC / 8)) * TI_NC;
      if (j < C / 16) {
        cpAsync16(w0 + off, Wpg + (size_t)k * 4 * C + j * 32 + c, true);
        cpAsync16(w1 + off, Wpg + (size_t)k * 4 * C + 2 * C + j * 32 + c, true);
      } else {
        cpAsync16(w0 + off, Wg + (size_t)k * C + 2 * (j - C / 16) * TI_NC + c, true);
        cpAsync16(w1 + off, Wg + (size_t)k * C + (2 * (j - C / 16) + 1) * TI_NC + c, true);
      }
    }
    cpCommit();
  };
  issue(0, 0);
  lnRowsToShared<C, R, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  int lr0 = warp * 16 + g, lr1 = lr0 + 8;                          // the thread's rows within the block
  size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
  float m0 = pr0 != SIZE_MAX ? (mask ? __ldg(mask + pr0) : 1.f) : 0.f, m1 = pr1 != SIZE_MAX ? (mask ? __ldg(mask + pr1) : 1.f) : 0.f;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  for (int j = 0; j < steps; ++j) {
    int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < steps) issue(j + 1, st ^ 1);
    bool gating = j >= C / 16;
    const half *w0 = W0(st), *w1 = W1(st);
    float2 bp[TI_NC / 8], bq[TI_NC / 8];
    if constexpr (BIAS) {
#pragma unroll
      for (int nt = 0; nt < TI_NC / 8; ++nt) {
        int col = (gating ? 4 * C + 2 * (j - C / 16) * TI_NC : j * TI_NC) + nt * 8 + tig * 2;
        int qcol = gating ? col + TI_NC : 2 * C + col;
        bp[nt] = __ldg(reinterpret_cast<const float2*>(bias + col));
        bq[nt] = __ldg(reinterpret_cast<const float2*>(bias + qcol));
      }
    }
    float p[TI_NC / 8][4] = {}, q[TI_NC / 8][4] = {};
    constexpr int N2 = TI_NC / 16, STEPS = KS * N2;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + tiSw(kl, cl));
#pragma unroll
    for (int s = 0; s < STEPS; ++s) {
      const int ks = s / N2, n2 = s % N2;
      ldsm4t(f1, w1 + tiSw(ks * 16 + kl, n2 * 16 + cl));
      mma16816(p[2 * n2], xa[ks], f0[0], f0[1]); mma16816(p[2 * n2 + 1], xa[ks], f0[2], f0[3]);
      if (s + 1 < STEPS) {
        const int nks = (s + 1) / N2, nn2 = (s + 1) % N2;
        ldsm4t(f0, w0 + tiSw(nks * 16 + kl, nn2 * 16 + cl));
      }
      mma16816(q[2 * n2], xa[ks], f1[0], f1[1]); mma16816(q[2 * n2 + 1], xa[ks], f1[2], f1[3]);
    }
    if constexpr (BIAS) {
#pragma unroll
      for (int nt = 0; nt < TI_NC / 8; ++nt) {
        float b0 = bp[nt].x, b1 = bp[nt].y, g0 = bq[nt].x, g1 = bq[nt].y;
        p[nt][0] += b0; p[nt][1] += b1; p[nt][2] += b0; p[nt][3] += b1;
        q[nt][0] += g0; q[nt][1] += g1; q[nt][2] += g0; q[nt][3] += g1;
      }
    }
    if (gating) {                       // t2, row-major: columns (j - C/16)*32 + nt*8 + 2 tig
      int c0 = 2 * (j - C / 16) * TI_NC;                    // p the first tile's columns, q the second's
      half* Ys = Xs + warp * 16 * LDX;
      constexpr int W2 = 2 * TI_NC;
#pragma unroll
      for (int nt = 0; nt < TI_NC / 8; ++nt) {
        int c = nt * 8 + tig * 2;
        *reinterpret_cast<half2*>(Ys + g * LDX + c) = __floats2half2_rn(p[nt][0], p[nt][1]);
        *reinterpret_cast<half2*>(Ys + (g + 8) * LDX + c) = __floats2half2_rn(p[nt][2], p[nt][3]);
        *reinterpret_cast<half2*>(Ys + g * LDX + TI_NC + c) = __floats2half2_rn(q[nt][0], q[nt][1]);
        *reinterpret_cast<half2*>(Ys + (g + 8) * LDX + TI_NC + c) = __floats2half2_rn(q[nt][2], q[nt][3]);
      }
      __syncwarp();
      const int r_base = lane / (W2 / 8), c = (lane % (W2 / 8)) * 8;
#pragma unroll
      for (int i = 0; i < 16 * (W2 / 8) / 32; ++i) {
        int r = i * (32 / (W2 / 8)) + r_base;
        size_t row = row0 + warp * 16 + r;
        if (row < pp) *reinterpret_cast<uint4*>(t2 + row * C + c0 + c) = *reinterpret_cast<const uint4*>(Ys + r * LDX + c);
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < TI_NC / 8; ++nt) {
        int ch = nt * 4 + tig;                    // (sigmH: the product is rounded to 16 bits next)
        Ta[ch * LDT + lr0] = TA(p[nt][0] * sigmH(q[nt][0]) * m0);
        Tb[ch * LDT + lr0] = TA(p[nt][1] * sigmH(q[nt][1]) * m0);
        Ta[ch * LDT + lr1] = TA(p[nt][2] * sigmH(q[nt][2]) * m1);
        Tb[ch * LDT + lr1] = TA(p[nt][3] * sigmH(q[nt][3]) * m1);
      }
      __syncthreads();
      if (row0 + r8 < cs) {
        #pragma unroll
        for (int it = 0; it < (16 * (R / 8) + NTH - 1) / NTH; ++it) {
          int ch = ch0 + it * (NTH / (R / 8));
          if ((16 * (R / 8)) % NTH != 0 && ch >= 16) break;
          size_t at = (size_t)(j * 16 + ch) * cs + row0 + r8;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + ch * LDT + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + ch * LDT + r8);
        }
      }
    }
  }
}

// pair += (LN_center(prod) Wout) * sigmoid(t2); prod channel-major [C][pairs] f32
template <int C, int WARPS, class TP, bool BIAS, class PT>
__global__ void __launch_bounds__(WARPS * 32) triOutK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Wout, const half* __restrict__ t2,
    float* __restrict__ pair, int n, int np, size_t cs, const float* __restrict__ bias) {
  const size_t pp = (size_t)np * np;
  constexpr int PV = 16 / sizeof(TP);                               // product elements in 16 bytes
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDP = R + PV, LDX = C + 8, LDW = C + 8, KS = C / 16, NT = C / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem;                                           // [C][LDW], the whole output projection
  half* Xs = Ws + C * LDW;                                          // [R][LDX]
  TP* Ps = (TP*)(Xs + R * LDX);                                     // [C][LDP]
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  for (int t = threadIdx.x; t < C * (C / 8); t += NTH) {
    int k = t / (C / 8), c = (t % (C / 8)) * 8;
    cpAsync16(Ws + k * LDW + c, Wout + (size_t)k * C + c, true);
  }
  cpCommit();
  for (int t = threadIdx.x; t < C * (R / PV); t += NTH) {           // 16 bytes a thread
    int c = t / (R / PV), r = (t % (R / PV)) * PV;
    size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();
  for (int r = warp; r < R; r += WARPS) {                            // the center norm, a warp a row
    float v[C / 32]; float s = 0.f;
    for (int k = 0; k < C / 32; ++k) { v[k] = (float)Ps[(lane + 32 * k) * LDP + r]; s += v[k]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C, q = 0.f;
    for (int k = 0; k < C / 32; ++k) { float d = v[k] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    float inv = rsqrtf(q / C + 1e-5f);
    for (int k = 0; k < C / 32; ++k) {
      int c = lane + 32 * k;
      Xs[r * LDX + c] = __float2half((v[k] - mean) * inv * cnScale[c] + cnOffset[c]);
    }
  }
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  float acc[NT][4] = {};
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
    for (int et = 0; et < NT; et += 2) {
      uint32_t f[4];
      ldsm4t(f, Ws + (ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * LDW + (et + (lane >> 4)) * 8);
      mma16816(acc[et], xa[ks], f[0], f[1]);
      mma16816(acc[et + 1], xa[ks], f[2], f[3]);
    }
  }
  // padded rows (t2 is in the padded space too) back to pairs
  size_t r0 = row0 + warp * 16 + g, r1 = r0 + 8;
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;    // 32-bit: a 64-bit divide is ~70 instructions
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  size_t p0 = pairOf(r0), p1 = pairOf(r1);
#pragma unroll
  for (int et = 0; et < NT; ++et) {
    int c = et * 8 + tig * 2;
    float ob0 = 0.f, ob1 = 0.f;      // (the output projection's bias, where the model has one)
    if constexpr (BIAS) { ob0 = bias[c]; ob1 = bias[c + 1]; }
    if (p0 != SIZE_MAX) {
      float2 gt = __half22float2(*reinterpret_cast<const half2*>(t2 + r0 * C + c));
      float2 v = pairLd2<PT>(pair, p0 * C + c);
      v.x += (acc[et][0] + ob0) * sigmH(gt.x); v.y += (acc[et][1] + ob1) * sigmH(gt.y); pairSt2<PT>(pair, p0 * C + c, v);
    }
    if (p1 != SIZE_MAX) {
      float2 gt = __half22float2(*reinterpret_cast<const half2*>(t2 + r1 * C + c));
      float2 v = pairLd2<PT>(pair, p1 * C + c);
      v.x += (acc[et][2] + ob0) * sigmH(gt.x); v.y += (acc[et][3] + ob1) * sigmH(gt.y); pairSt2<PT>(pair, p1 * C + c, v);
    }
  }
}

// triOutK as a PERSISTENT kernel: each block keeps the output projection in shared memory for
// every tile it takes and prefetches its next product tile while it computes the current one
// (the one-shot kernel loaded 32 KB of weights and its tile, then computed, at two blocks an SM)
template <int C, int WARPS, class TP, bool BIAS, class PT>
__global__ void __launch_bounds__(WARPS * 32) triOutPK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Wout, const half* __restrict__ t2,
    float* __restrict__ pair, int n, int np, size_t cs, const float* __restrict__ bias) {
  const size_t pp = (size_t)np * np;
  constexpr int PV = 16 / sizeof(TP);
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDP = R + PV, LDX = C + 8, LDW = C + 8, KS = C / 16, NT = C / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem;                                           // [C][LDW]
  half* Xs = Ws + C * LDW;                                          // [R][LDX]
  TP* Pst = (TP*)(Xs + R * LDX);                                    // two stages of [C][LDP]
  // the center norm's scale and offset, read once: a thread's half row of them was 128 scalar loads a
  // tile from global memory, four times the epilogue's (ncu: lg_throttle the kernel's top stall)
  float* Ns = (float*)(Pst + 2 * C * LDP);                           // [2][C]
  for (int c = threadIdx.x; c < C; c += NTH) { Ns[c] = cnScale[c]; Ns[C + c] = cnOffset[c]; }
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t tiles = (pp + R - 1) / R;
  {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < (C * (C / 8)) / NTH; ++it) {
      int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
  }
  const int c0_p = (int)threadIdx.x / (R / PV), r0_p = ((int)threadIdx.x % (R / PV)) * PV;
  auto issue = [&](size_t tile, int st) {
    TP* Ps = Pst + st * C * LDP;
    size_t row = tile * R + r0_p;
    bool ok = row < cs;
    const TP* srcBase = prod + (ok ? row : 0);
#pragma unroll
    for (int it = 0; it < (C * (R / PV)) / NTH; ++it) {
      int c = c0_p + it * (NTH / (R / PV));
      cpAsync16(Ps + c * LDP + r0_p, srcBase + (size_t)c * cs, ok);
    }
    cpCommit();
  };
  size_t tile = blockIdx.x;
  if (tile < tiles) issue(tile, 0); else cpCommit();
  for (int it = 0; tile < tiles; ++it, tile += gridDim.x) {
    int st = it & 1;
    size_t next = tile + gridDim.x;
    if (next < tiles) { issue(next, st ^ 1); cpWait<1>(); }
    else cpWait<0>();
    // the epilogue's operands, loaded now so the norm and the GEMM cover their latency (one block
    // an SM: nothing else would)
    auto pairOf = [&](size_t q) -> size_t {
      if (q >= pp) return SIZE_MAX;
      unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
      return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
    };
    // in the epilogue's layout (below): half hh of the columns, piece i - row i * 2 + lane / 16 of the
    // warp's 16, columns hh * 64 + (lane % 16) * 4 .. + 4 - so a load is 16 bytes of pair and 8 of gate,
    // whole rows, where a fragment's layout was 8 and 4 bytes in each of 8 rows (ncu: lg_throttle 35%)
    constexpr int EP = 16 * (C / 2) / 4 / 32;                       // pieces a lane, a half
    static_assert(C == 128 && EP == 8, "the epilogue is laid out for C 128");
    size_t pe[EP]; float4 pv[2][EP]; uint2 gv[2][EP];
#pragma unroll
    for (int i = 0; i < EP; ++i) {
      size_t rr = tile * R + warp * 16 + i * 2 + (lane >> 4);
      pe[i] = pairOf(rr);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        int c = hh * (C / 2) + (lane & 15) * 4;
        if (pe[i] != SIZE_MAX) { pv[hh][i] = pairLd4<PT>(pair, pe[i] * C + c); gv[hh][i] = *reinterpret_cast<const uint2*>(t2 + rr * C + c); }
      }
    }
    __syncthreads();
    const TP* Ps = Pst + st * C * LDP;
    // the center norm, a THREAD a row: the tile is channel-major, so a warp reading one row across
    // its channels hit four-way bank conflicts; a thread per row reads 32 consecutive rows a warp,
    // and writes its row in 16-byte pieces (rows 272 bytes apart cover all 32 banks)
    // (two adjacent lanes a row, each over half the channels: R rows are half the block's threads)
    static_assert(2 * R == NTH, "a row is two threads");
    {
      int r = threadIdx.x >> 1, cb = (threadIdx.x & 1) * (C / 2);
      float s = 0.f;
#pragma unroll 8
      for (int c = cb; c < cb + C / 2; ++c) s += (float)Ps[c * LDP + r];
      s += __shfl_xor_sync(~0u, s, 1);
      float mean = s / C, q = 0.f;
#pragma unroll 8
      for (int c = cb; c < cb + C / 2; ++c) { float d = (float)Ps[c * LDP + r] - mean; q += d * d; }
      q += __shfl_xor_sync(~0u, q, 1);
      float inv = rsqrtf(q / C + 1e-5f);
#pragma unroll
      for (int c0 = cb; c0 < cb + C / 2; c0 += 8) {
        uint32_t w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          int c = c0 + 2 * e;
          w[e] = pack2(((float)Ps[c * LDP + r] - mean) * inv * Ns[c] + Ns[C + c],
                       ((float)Ps[(c + 1) * LDP + r] - mean) * inv * Ns[c + 1] + Ns[C + c + 1]);
        }
        *reinterpret_cast<uint4*>(Xs + r * LDX + c0) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
    __syncthreads();
    float acc[NT][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t xa[2][4], f[2][4];
    ldsm4(xa[0], Xs + (warp * 16 + (lane & 15)) * LDX + cl);
    ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int xcur = ks & 1;
#pragma unroll
      for (int et = 0; et < NT; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NT) ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (et + 2) * 8 + cl);
        else if (ks + 1 < KS) {
          ldsm4(xa[xcur ^ 1], Xs + (warp * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + cl);
          ldsm4t(f[0], Ws + ((ks + 1) * 16 + kl) * LDW + cl);
        }
        mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]);
        mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]);
      }
    }
    // the accumulators through the warp's own Xs rows (dead since its fragments were loaded; the next
    // tile's norm writes them after the loop's last barrier), 64 f32 columns at a time - 16 rows of 68
    // floats is exactly those rows' 4352 bytes - then written back as whole-row pieces
    float* Ys = reinterpret_cast<float*>(Xs + warp * 16 * LDX);
    constexpr int LDY = C / 2 + 4;
    static_assert(16 * LDY * 4 <= 16 * LDX * 2, "a half of the warp's accumulators fits in its rows");
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int e8 = 0; e8 < NT / 2; ++e8) {
        int et = hh * (NT / 2) + e8, c = e8 * 8 + tig * 2;
        *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < EP; ++i) {
        if (pe[i] == SIZE_MAX) continue;
        int rl = i * 2 + (lane >> 4), cl = (lane & 15) * 4, c = hh * (C / 2) + cl;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl), v = pv[hh][i];
        float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gv[hh][i].x));
        float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gv[hh][i].y));
        if constexpr (BIAS) {
          float4 b4 = *reinterpret_cast<const float4*>(bias + c);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x * sigmH(g01.x); v.y += a4.y * sigmH(g01.y);
        v.z += a4.z * sigmH(g23.x); v.w += a4.w * sigmH(g23.y);
        pairSt4<PT>(pair, pe[i] * C + c, v);
      }
      __syncwarp();
    }
    __syncthreads();                                                 // Xs and this stage are reused
  }
}
template <int C, int RW, int SETS, class TP, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1) triOutSK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Wout, const half* __restrict__ t2,
    float* __restrict__ pair, int n, int np, size_t cs, const float* __restrict__ bias) {
  const size_t pp = (size_t)np * np;
  constexpr int PV = 16 / sizeof(TP), WARPS = RW * SETS, R = 16 * RW, NTH = 32 * WARPS, LDP = R + PV, LDX = C + 8, LDW = C + 8, KS = C / 16;
  constexpr int CS = C / SETS, NTC = CS / 8, LDY = CS + 4, TPR = NTH / R, CPT = C / TPR;
  static_assert(C == 128 && NTC % 2 == 0 && CPT % 8 == 0 && (C * (C / 8)) % NTH == 0 && (C * (R / PV)) % NTH == 0, "whole pieces a thread");
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem;                                           // [C][LDW]
  half* Xs = Ws + C * LDW;                                          // [R][LDX]
  TP* Ps = (TP*)(Xs + R * LDX);                                     // [C][LDP]
  float* Ns = (float*)(Ps + C * LDP);                               // [2][C]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW;
  float* Ys = Ns + 2 * C + warp * 16 * LDY;
  for (int c = threadIdx.x; c < C; c += NTH) { Ns[c] = cnScale[c]; Ns[C + c] = cnOffset[c]; }
  const size_t tile = blockIdx.x;
  {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < (C * (C / 8)) / NTH; ++it) {
      const int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
    const int c0_p = (int)threadIdx.x / (R / PV), r0_p = ((int)threadIdx.x % (R / PV)) * PV;
    const size_t row = tile * R + r0_p;
    const bool ok = row < cs;
    const TP* srcBase = prod + (ok ? row : 0);
#pragma unroll
    for (int it = 0; it < (C * (R / PV)) / NTH; ++it) {
      const int c = c0_p + it * (NTH / (R / PV));
      cpAsync16(Ps + c * LDP + r0_p, srcBase + (size_t)c * cs, ok);
    }
    cpCommit();
  }
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  // the set's columns of the warp's 16 rows, as the epilogue takes them: piece i - rows i * RPI + lane / LR, four columns
  constexpr int LR = CS / 4, RPI = 32 / LR, EP = 16 / RPI;
  const int ec = set * CS + (lane % LR) * 4;
  size_t pe[EP]; float4 pv[EP]; uint2 gv[EP];
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    const size_t rr = tile * R + rw * 16 + i * RPI + lane / LR;
    pe[i] = pairOf(rr);
    if (pe[i] != SIZE_MAX) { pv[i] = pairLd4<PT>(pair, pe[i] * C + ec); gv[i] = *reinterpret_cast<const uint2*>(t2 + rr * C + ec); }
  }
  cpWait<0>();
  __syncthreads();
  {
    // the centre norm, TPR adjacent lanes a row, each over C / TPR channels
    const int r = threadIdx.x / TPR, cb = ((int)threadIdx.x % TPR) * CPT;
    float s = 0.f;
#pragma unroll 8
    for (int c = cb; c < cb + CPT; ++c) { s += (float)Ps[c * LDP + r]; }
#pragma unroll
    for (int o = 1; o < TPR; o <<= 1) { s += __shfl_xor_sync(~0u, s, o); }
    const float mean = s / C;
    float q = 0.f;
#pragma unroll 8
    for (int c = cb; c < cb + CPT; ++c) { const float d = (float)Ps[c * LDP + r] - mean; q += d * d; }
#pragma unroll
    for (int o = 1; o < TPR; o <<= 1) { q += __shfl_xor_sync(~0u, q, o); }
    const float inv = rsqrtf(q / C + 1e-5f);
#pragma unroll
    for (int c0 = cb; c0 < cb + CPT; c0 += 8) {
      uint32_t w[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int c = c0 + 2 * e;
        w[e] = pack2(((float)Ps[c * LDP + r] - mean) * inv * Ns[c] + Ns[C + c],
                     ((float)Ps[(c + 1) * LDP + r] - mean) * inv * Ns[c + 1] + Ns[C + c + 1]);
      }
      *reinterpret_cast<uint4*>(Xs + r * LDX + c0) = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
  __syncthreads();
  float acc[NTC][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8, wc = set * CS + cl;
  {
    uint32_t xa[2][4], f[2][4];
    ldsm4(xa[0], Xs + (rw * 16 + (lane & 15)) * LDX + cl);
    ldsm4t(f[0], Ws + kl * LDW + wc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int xcur = ks & 1;
#pragma unroll
      for (int et = 0; et < NTC; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NTC) { ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (et + 2) * 8 + wc); }
        else if (ks + 1 < KS) {
          ldsm4(xa[xcur ^ 1], Xs + (rw * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + cl);
          ldsm4t(f[cur ^ 1], Ws + ((ks + 1) * 16 + kl) * LDW + wc);
        }
        mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]);
        mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]);
      }
    }
  }
#pragma unroll
  for (int e8 = 0; e8 < NTC; ++e8) {
    const int c = e8 * 8 + tig * 2;
    *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[e8][0], acc[e8][1]);
    *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[e8][2], acc[e8][3]);
  }
  __syncwarp();
  const float4 b4 = bias ? *reinterpret_cast<const float4*>(bias + ec) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    if (pe[i] == SIZE_MAX) continue;
    const int rl = i * RPI + lane / LR;
    float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + (lane % LR) * 4), v = pv[i];
    const float2 g01 = __half22float2(*reinterpret_cast<const half2*>(&gv[i].x));
    const float2 g23 = __half22float2(*reinterpret_cast<const half2*>(&gv[i].y));
    a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
    v.x += a4.x * sigmH(g01.x); v.y += a4.y * sigmH(g01.y);
    v.z += a4.z * sigmH(g23.x); v.w += a4.w * sigmH(g23.y);
    pairSt4<PT>(pair, pe[i] * C + ec, v);
  }
}

// out[h][row] = (LN(x[row]) W)[h] for a projection to few heads (N a multiple of 16, W (C, N)):
// the single track's pair logits, the pair read once and written head-major (the layout the
// softmax reads) through shared memory.
template <int C, int N, int WARPS, class PT>
__global__ void __launch_bounds__(WARPS * 32, C <= 128 ? 4 : 3) lnHeadsK(const float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ Wp, float* __restrict__ out, size_t rows,
    half* __restrict__ biasOut, int L, int H, int stride, bool tr, size_t r0,
    const float* __restrict__ pairMask, const float* __restrict__ rowBias) {
  static_assert(N % 16 == 0, "the column loop takes 16 at a time");
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDX = C + 8, LDW = N + 8, KS = C / 16, LDO = R + 4;
  static_assert((size_t)N * LDO * 4 <= (size_t)R * LDX * 2, "Os fits in Xs");
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem; half* Ws = Xs + R * LDX; float* Os = (float*)smem;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  {
    const int k0 = (int)threadIdx.x / (N / 8), c0 = ((int)threadIdx.x % (N / 8)) * 8;
#pragma unroll
    for (int it = 0; it < (C * (N / 8) + NTH - 1) / NTH; ++it) {
      int k = k0 + it * (NTH / (N / 8));
      if ((C * (N / 8)) % NTH == 0 || k < C) cpAsync16(Ws + k * LDW + c0, Wp + (size_t)k * N + c0, true);
    }
  }
  cpCommit();
  lnRowsToShared<C, R, WARPS, PT>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                              lnScale, lnOffset, Xs, LDX, warp, lane);
  int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  float rb0 = (rowBias && row0 + lr0 < rows) ? __ldg(rowBias + row0 + lr0) : 0.f;
  float rb1 = (rowBias && row0 + lr1 < rows) ? __ldg(rowBias + row0 + lr1) : 0.f;
  cpWait<0>();
  __syncthreads();
  float acc[N / 8][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t xa[2][4], f[2][4];
  ldsm4(xa[0], Xs + (warp * 16 + (lane & 15)) * LDX + cl);
  ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int xcur = ks & 1;
#pragma unroll
    for (int n2 = 0; n2 < N / 16; ++n2) {
      const int cur = (ks * (N / 16) + n2) & 1;
      if (n2 + 1 < N / 16) ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (n2 + 1) * 16 + cl);
      else if (ks + 1 < KS) {
        ldsm4(xa[xcur ^ 1], Xs + (warp * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + cl);
        ldsm4t(f[cur ^ 1], Ws + ((ks + 1) * 16 + kl) * LDW + cl);
      }
      mma16816(acc[2 * n2], xa[xcur], f[cur][0], f[cur][1]); mma16816(acc[2 * n2 + 1], xa[xcur], f[cur][2], f[cur][3]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int nt = 0; nt < N / 8; ++nt) {
    int h = nt * 8 + tig * 2;
    Os[h * LDO + lr0] = acc[nt][0] + rb0; Os[(h + 1) * LDO + lr0] = acc[nt][1] + rb0;
    Os[h * LDO + lr1] = acc[nt][2] + rb1; Os[(h + 1) * LDO + lr1] = acc[nt][3] + rb1;
  }
  __syncthreads();
  if (biasOut) {
    const int r = (int)threadIdx.x & (R - 1), h0 = (int)threadIdx.x / R;
    if (row0 + r >= rows) return;
    unsigned ij = (unsigned)(r0 + row0 + r), ul = (unsigned)L, i = ij / ul, j = ij - i * ul;
    const float pm = pairMask ? 1e9f * (__ldg(pairMask + ij) - 1.f) : 0.f;
    if (tr) { unsigned x = i; i = j; j = x; }
    for (int h = h0; h < H; h += NTH / R) {
      float v = Os[h * LDO + r] + pm;
      biasOut[((size_t)h * L + i) * stride + j] = __float2half(fmaxf(v * LOG2E, -6e4f));
      if (j == ul - 1) for (int pad = L; pad < stride; ++pad) biasOut[((size_t)h * L + i) * stride + pad] = __float2half(0.f);
    }
    return;
  }
  const int h0 = (int)threadIdx.x / R, r = (int)threadIdx.x % R;
  if (row0 + r < rows) {
#pragma unroll
    for (int it = 0; it < (N * R + NTH - 1) / NTH; ++it) {
      int h = h0 + it * (NTH / R);
      if ((N * R) % NTH == 0 || h < N) out[(size_t)h * rows + row0 + r] = Os[h * LDO + r];
    }
  }
}
template <int C, int NQ, int WARPS, class PT, int NCI, int MT,
          int MINB>
__global__ void __launch_bounds__(WARPS * 32, fitBlocks(MINB, gridInSmem(WARPS, NCI, C))) gridInK(const float* __restrict__ pair, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ Wq, half* __restrict__ out, int n, size_t q0,
    size_t rows, bool tr, const half* __restrict__ Wb, half* __restrict__ bias, int heads, int stride, bool swap,
    const float* __restrict__ qb,                                                                          
    uint8_t* __restrict__ kv8,                                                                                           
    uint8_t* __restrict__ vt8,                                                                                        
                                                                                                                                
    size_t wlo, size_t whi) 
{     // q, k, v and gate for rows [wlo, whi) only (out, kv8 and vt8 from wlo, whole
                                                 // grid rows); every row's LN, and its bias where `bias` - see gridInRaw
  constexpr int R = 16 * WARPS * MT, XR = 16 * WARPS, NTH = 32 * WARPS, LDX = C + 8, NC = NCI, LDW = NC + 8, KS = C / 16;   // NC: weight columns a stage
  extern __shared__ __align__(16) unsigned char smem[];
  // stage 0 of Wst sits at smem[0 .. C*LDW); Xs sits right after stage 0 during the prologue (aliasing stage 1 of Wst + YsBase,
  // which are only written after every warp has loaded its xa fragments from Xs), shrinking 4-warp NC=32 smem to 27.0 KB (2 blocks/SM on 64 KB T4)
  half* Wst = (half*)smem;                                         // two stages of [C][LDW]
  half* Xs = Wst + C * LDW;                                        // [XR][LDX] in prologue
  half* YsBase = Wst + 2 * C * LDW;                                // [WARPS * 16][LDW] in chunk loop
  half* Wbs = Wst;                                                 // [C][24], the bias projection (reuses Wst after chunks)
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  constexpr int ITER = (C * (NC / 8) + NTH - 1) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0 = ((int)threadIdx.x % (NC / 8)) * 8;
  const int wOff0 = k0 * LDW + c0;
  const half* wq0 = Wq + (size_t)k0 * NQ + c0;
  auto stage = [&](int j, int st, auto&& op) {
    half* w = Wst + st * C * LDW + wOff0;
    const half* s = wq0 + j * NC;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      if ((C * (NC / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= C * (NC / 8)) break;
      op(it, w + it * (NTH / (NC / 8)) * LDW, s + (size_t)it * (NTH / (NC / 8)) * NQ);
    }
  };
  auto issue = [&](int j, int st) { stage(j, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); }); cpCommit(); };
#if LF_REG_STAGES
  RegStage<ITER> next;                // (sm_75: the next chunk's weights held in registers across this chunk)
#endif
  issue(0, 0);
  uint32_t xa[MT][KS][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    if (mt > 0) __syncthreads();
    lnRowsToShared<C, XR, WARPS, PT>(pair, [&](int r) {
        size_t q = row0 + (MT == 1 ? r : ((r >> 4) * MT + mt) * 16 + (r & 15));
        if (q >= rows) return (size_t)SIZE_MAX;
        size_t Q = q0 + q;
        if (!tr) return Q;
        unsigned u = (unsigned)Q, a = u / (unsigned)n;           // 32-bit: a 64-bit divide is ~70 instructions
        return (size_t)(u - a * (unsigned)n) * n + a;
      }, lnScale, lnOffset, Xs, LDX, warp, lane);
    if (mt + 1 == MT) {
#if !LF_REG_STAGES
      cpWait<0>();
#endif
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldsm4(xa[mt][ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  }
  __syncthreads();
  const int chunks = NQ / NC;
  const size_t wRows = (whi < rows ? whi : rows) - wlo;
  // a block of rows wholly outside the window: its LN'd rows to the bias alone (block-uniform, so its barriers are)
  if (row0 >= wlo + wRows || row0 + R <= wlo) {
    if (!bias) return;
    cpWait<0>();
    __syncthreads();
    for (int t = threadIdx.x; t < C * 2; t += NTH) {
      int k = t / 2, c = (t % 2) * 8;
      cpAsync16(Wbs + k * 24 + c, Wb + (size_t)k * 16 + c, true);
    }
    cpCommit();
    goto biasOnly;
  }
  {
#if !LF_REG_STAGES
  if (1 < chunks) issue(1, 1);
  else if (bias) {
    const int kb0 = (int)threadIdx.x >> 1, cb0 = ((int)threadIdx.x & 1) * 8;
#pragma unroll
    for (int it = 0; it < (C * 2 + NTH - 1) / NTH; ++it) {
      int k = kb0 + it * (NTH / 2);
      if ((C * 2) % NTH == 0 || k < C) cpAsync16(Wbs + k * 24 + cb0, Wb + (size_t)k * 16 + cb0, true);
    }
    cpCommit();
  }
#endif
  const int r_base = lane / (NC / 8), c_out = (lane % (NC / 8)) * 8;
  for (int j = 0; j < chunks; ++j) {
    int st = j & 1;
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, st ^ 1, [&](int i, half*, const half* src) { next.load(i, src); });
#endif
    // the bias read BEFORE the MMAs, so its global latency hides behind them: read after, the adds waiting on it were a
    // fifth of the kernel's stall samples (ncu, AF2 at 600 residues); the same adds, so byte-identical
    float2 qbv[NC / 8];
    if (qb && j * NC >= 3 * (NQ / 4)) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + j * NC + nt * 8 + tig * 2));
    }
#if LF_REG_STAGES
    __syncthreads();
#else
    if (j > 0) {
      cpWait<0>();
      __syncthreads();
      if (j + 1 < chunks) issue(j + 1, st ^ 1);
      else if (bias) {
        const int kb0 = (int)threadIdx.x >> 1, cb0 = ((int)threadIdx.x & 1) * 8;
#pragma unroll
        for (int it = 0; it < (C * 2 + NTH - 1) / NTH; ++it) {
          int k = kb0 + it * (NTH / 2);
          if ((C * 2) % NTH == 0 || k < C) cpAsync16(Wbs + k * 24 + cb0, Wb + (size_t)k * 16 + cb0, true);
        }
        cpCommit();
      }
    }
#endif
    const half* w = Wst + st * C * LDW;
    float acc[MT][NC / 8][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t f[2][4];
    ldsm4t(f[0], w + kl * LDW + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        const int cur = (ks * (NC / 16) + n2) & 1;
        if (n2 + 1 < NC / 16) ldsm4t(f[cur ^ 1], w + (ks * 16 + kl) * LDW + (n2 + 1) * 16 + cl);
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + ((ks + 1) * 16 + kl) * LDW + cl);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816(acc[mt][2 * n2], xa[mt][ks], f[cur][0], f[cur][1]);
          mma16816(acc[mt][2 * n2 + 1], xa[mt][ks], f[cur][2], f[cur][3]);
        }
      }
    }
    if (qb && j * NC >= 3 * (NQ / 4)) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        float b0 = qbv[nt].x, b1 = qbv[nt].y;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          acc[mt][nt][0] += b0; acc[mt][nt][1] += b1; acc[mt][nt][2] += b0; acc[mt][nt][3] += b1;
        }
      }
    }
    // through the warp's own rows of YsBase (16 x LDW per warp) so a
    // store is 16 bytes a lane, whole 128-byte rows, rather than 4 bytes in each of 8 rows: 781 -> 595 ms
    // over a 1,044-token fold's 424 calls, 59.1 -> 44.8 at 261, the fold byte-identical
    half* Ys = YsBase + warp * 16 * LDW;
    constexpr int WQ = NQ / 4;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      if (mt > 0) __syncwarp();
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        int c = nt * 8 + tig * 2;
        *reinterpret_cast<half2*>(Ys + g * LDW + c) = __floats2half2_rn(acc[mt][nt][0], acc[mt][nt][1]);
        *reinterpret_cast<half2*>(Ys + (g + 8) * LDW + c) = __floats2half2_rn(acc[mt][nt][2], acc[mt][nt][3]);
      }
      __syncwarp();
      size_t tileRow0 = row0 + (warp * MT + mt) * 16;
      if (kv8 && j * NC >= WQ && j * NC < 3 * WQ) {        // k or v: e4m3, 8 bytes a lane
        const bool isV = j * NC >= 2 * WQ;
        uint8_t* dst = kv8 + (isV ? wRows * WQ : (size_t)0) + (j * NC) % WQ;
        auto e2 = [](uint32_t h) -> uint32_t {
          __half2_raw r; r.x = (unsigned short)(h & 0xFFFF); r.y = (unsigned short)(h >> 16);
          return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
        };
#pragma unroll
        for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
          int r = i * (32 / (NC / 8)) + lane / (NC / 8), c = (lane % (NC / 8)) * 8;
          size_t row = tileRow0 + r;
          if (row < rows && row >= wlo && row - wlo < wRows) {
            row -= wlo;
            uint4 h = *reinterpret_cast<const uint4*>(Ys + r * LDW + c);
            uint2 v8 = make_uint2(e2(h.x) | e2(h.y) << 16, e2(h.z) | e2(h.w) << 16);
            if (isV && vt8) {
              // byte by byte into [grid row][dim][NK], a grid row's last key also zeroing its group's padding
              const unsigned nk = ((unsigned)n + 63u) & ~63u, gr = (unsigned)row / (unsigned)n, pos = (unsigned)row - gr * (unsigned)n;
              uint8_t* col = vt8 + ((size_t)gr * WQ + (j * NC) % WQ + c) * nk + (pos & ~63u);
#pragma unroll
              for (int e = 0; e < 8; ++e)
                col[(size_t)e * nk + vtPerm64(pos & 63u)] = (uint8_t)((e < 4 ? v8.x >> (8 * e) : v8.y >> (8 * (e - 4))) & 0xFFu);
              if (pos == (unsigned)n - 1)
                for (unsigned lk = (pos & 63u) + 1; lk < 64 && (pos & ~63u) + lk < nk; ++lk)
#pragma unroll
                  for (int e = 0; e < 8; ++e) col[(size_t)e * nk + vtPerm64(lk)] = 0;
            } else *reinterpret_cast<uint2*>(dst + row * WQ + c) = v8;
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
          int r = i * (32 / (NC / 8)) + r_base;
          size_t row = tileRow0 + r;
          if (row < rows && row >= wlo && row - wlo < wRows)
            *reinterpret_cast<uint4*>(out + (row - wlo) * NQ + j * NC + c_out) = *reinterpret_cast<const uint4*>(Ys + r * LDW + c_out);
        }
      }
    }
    __syncwarp();
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, st ^ 1, [&](int i, half* d, const half*) { next.store(i, d); });
    __syncthreads();
#endif
  }
  }
  if (bias) {
#if LF_REG_STAGES
    if (row0 < wlo + wRows && row0 + R > wlo) {     // (a block outside the window loaded it already)
      for (int t = threadIdx.x; t < C * 2; t += NTH) {
        int k = t / 2, c = (t % 2) * 8;
        cpAsync16(Wbs + k * 24 + c, Wb + (size_t)k * 16 + c, true);
      }
      cpCommit();
    }
#endif
  biasOnly:
    cpWait<0>();
    __syncthreads();
    float acc[MT][2][4] = {};
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t f[2][4];
    ldsm4t(f[0], Wbs + kl * 24 + cl);
    if (heads <= 8) {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) ldsm4t(f[cur ^ 1], Wbs + ((ks + 1) * 16 + kl) * 24 + cl);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(acc[mt][0], xa[mt][ks], f[cur][0], f[cur][1]);
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) ldsm4t(f[cur ^ 1], Wbs + ((ks + 1) * 16 + kl) * 24 + cl);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816(acc[mt][0], xa[mt][ks], f[cur][0], f[cur][1]);
          mma16816(acc[mt][1], xa[mt][ks], f[cur][2], f[cur][3]);
        }
      }
    }
    if (swap == tr) {
      half* Ys = YsBase + warp * 16 * 20;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0) __syncwarp();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          if (nt == 1 && heads <= 8) break;
          int h = nt * 8 + tig * 2;
          Ys[h * 20 + g] = __float2half(LOG2E * acc[mt][nt][0]);
          Ys[(h + 1) * 20 + g] = __float2half(LOG2E * acc[mt][nt][1]);
          Ys[h * 20 + g + 8] = __float2half(LOG2E * acc[mt][nt][2]);
          Ys[(h + 1) * 20 + g + 8] = __float2half(LOG2E * acc[mt][nt][3]);
        }
        __syncwarp();
        int r = lane & 15;
        size_t q = row0 + (warp * MT + mt) * 16 + r;
        if (q < rows) {
          unsigned Q = (unsigned)(q0 + q), qa = Q / (unsigned)n, qb = Q - qa * (unsigned)n;
          size_t base = (size_t)qa * stride + qb, hStep = (size_t)n * stride;
          for (int h = lane >> 4; h < heads; h += 2) bias[h * hStep + base] = Ys[h * 20 + r];
        }
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        size_t r0 = row0 + (warp * MT + mt) * 16 + g;
#pragma unroll
        for (int half8 = 0; half8 < 2; ++half8) {
          size_t q = r0 + half8 * 8;
          if (q >= rows) continue;
          unsigned Q = (unsigned)(q0 + q), qa = Q / (unsigned)n, qb = Q - qa * (unsigned)n;
          unsigned a = tr ? qb : qa, b = tr ? qa : qb;               // p = (a, b)
          size_t i = swap ? b : a, jj = swap ? a : b;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              int h = nt * 8 + tig * 2 + e;
              if (h < heads) bias[((size_t)h * n + i) * stride + jj] = __float2half(LOG2E * acc[mt][nt][half8 * 2 + e]);
            }
        }
      }
    }
  }
}
// pair[(j, r)] += (gathered[(r, j)] Wout) for output rows q0 .. q0+rows (the column direction)
// WQ 4 (a T4's): the weight streamed through one buffer a quarter of K at a time (32 rows, 9 KB) where it was held whole (35 KB) -
// the block 26 KB, two an SM where the 52 KB form held one (4 warps); each quarter's copy behind a barrier, the second block
// hiding it
template <int C, int WD, int WARPS, class PT, int WQ,
          int MINB>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, (C <= 128 && WARPS == 4 && WQ == 4) ? 2 : 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
gridOutK(const half* __restrict__ gathered, const half* __restrict__ Wout,
    float* __restrict__ pair, int n, size_t q0, size_t rows, bool tr, const float* __restrict__ ob) {
  // ob: the output projection's bias (AF2's and RoseTTAFold3's), or none
  constexpr int R = 16 * WARPS, NTH = 32 * WARPS, LDX = WD + 8, LDW = C + 8, KS = WD / 16, NT = C / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem; half* Xs = Ws + WD / WQ * LDW;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * R;
  // (braced: CUDA 12.2 compiled this `if constexpr` without braces as though the X loop below were inside it too, so
  // at WQ 4 the X tile was never loaded - every output its residual, pTM NaN - where CUDA 13 compiles it as written)
  if constexpr (WQ == 1) {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < WD * (C / 8) / NTH; ++it) {
      int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
  }
  {
    const int r0_ = (int)threadIdx.x / (WD / 8), c0 = ((int)threadIdx.x % (WD / 8)) * 8;
#pragma unroll
    for (int it = 0; it < R * (WD / 8) / NTH; ++it) {
      int r = r0_ + it * (NTH / (WD / 8));
      size_t q = row0 + r;
      cpAsync16(Xs + r * LDX + c0, gathered + (q < rows ? q : 0) * WD + c0, q < rows);
    }
  }
  cpCommit();
  // the residual's rows, read before the GEMM covers their latency, in the epilogue's layout: half hh of
  // the columns, piece i - row i * 2 + lane / 16 of the warp's 16, columns hh * 64 + (lane % 16) * 4 - so
  // the read-modify-write is 16 bytes a lane of whole rows, where a fragment's layout was 8 bytes in each
  // of 8 rows (ncu: 69% of the kernel's stall samples on those two lines)
  constexpr int EP = 16 * (C / 2) / 4 / 32, LPR = 32 / (C / 8);
  static_assert((C == 64 || C == 128) && WD == C, "the epilogue is laid out for C 64 or 128");
  const int rl0 = lane / (C / 8), cl0 = (lane % (C / 8)) * 4;
  // (a bf16 pair's rows held as their 16-bit words - 32 registers where float4s were 64; a third of the kernel's)
  constexpr bool PF = std::is_same_v<PT, float>;
  using PV = std::conditional_t<PF, float4, uint2>;
  unsigned pe[EP]; PV pv[2][EP];
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    size_t q = row0 + warp * 16 + i * LPR + rl0;
    if (q < rows) {
      unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;           // 32-bit: a 64-bit divide is ~70 instructions
      pe[i] = tr ? (Q - a * (unsigned)n) * (unsigned)n + a : Q;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        if constexpr (PF) pv[hh][i] = pairLd4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0);
        else pv[hh][i] = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + (size_t)pe[i] * C + hh * (C / 2) + cl0);
      }
    } else pe[i] = ~0u;
  }
  cpWait<0>();
  __syncthreads();
  // (LF_ACC16: the 16 x C output accumulated in f16 over WD - AF2's 128 - 32 registers where f32 took 64)
  constexpr bool A16 = LF_ACC16 && !PF;
  using AT = std::conditional_t<A16, uint32_t, float>;
  AT acc[NT][A16 ? 2 : 4] = {};
#if LF_REG_STAGES
  // (sm_75, no cp.async: the next quarter loaded into registers before this quarter's MMAs, stored after them)
  constexpr int QPT = WQ > 1 ? WD / WQ * (C / 8) / NTH : 1;
  static_assert(WQ == 1 || WD / WQ * (C / 8) % NTH == 0, "a quarter is a whole number of pieces a thread");
  RegStage<QPT> nextW;
  auto loadQ = [&](int q) {
#pragma unroll
    for (int i = 0; i < QPT; ++i) {
      int t = i * NTH + threadIdx.x, k = t / (C / 8), c = (t % (C / 8)) * 8;
      nextW.load(i, Wout + (size_t)(q * (WD / WQ) + k) * C + c);
    }
  };
  auto storeQ = [&] {
#pragma unroll
    for (int i = 0; i < QPT; ++i) {
      int t = i * NTH + threadIdx.x, k = t / (C / 8), c = (t % (C / 8)) * 8;
      nextW.store(i, Ws + k * LDW + c);
    }
  };
  if constexpr (WQ > 1) loadQ(0);
#endif
#pragma unroll
  for (int q = 0; q < WQ; ++q) {
    if constexpr (WQ > 1) {        // this quarter's weight rows into the one buffer, every warp done with the last quarter's
      if (q) __syncthreads();
#if LF_REG_STAGES
      storeQ();
      __syncthreads();
      if (q + 1 < WQ) loadQ(q + 1);
#else
      for (int t = threadIdx.x; t < WD / WQ * (C / 8); t += NTH) {
        int k = t / (C / 8), c = (t % (C / 8)) * 8;
        cpAsync16(Ws + k * LDW + c, Wout + (size_t)(q * (WD / WQ) + k) * C + c, true);
      }
      cpCommit(); cpWait<0>();
      __syncthreads();
#endif
    }
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    uint32_t xa[2][4], f[2][4];
    ldsm4(xa[0], Xs + (warp * 16 + (lane & 15)) * LDX + (q * (KS / WQ)) * 16 + (lane >> 4) * 8);
    ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
    for (int kq = 0; kq < KS / WQ; ++kq) {
      const int ks = q * (KS / WQ) + kq, xcur = kq & 1;
#pragma unroll
      for (int et = 0; et < NT; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NT) ldsm4t(f[cur ^ 1], Ws + (kq * 16 + kl) * LDW + (et + 2) * 8 + cl);
        else if (kq + 1 < KS / WQ) {
          ldsm4(xa[xcur ^ 1], Xs + (warp * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + (lane >> 4) * 8);
          ldsm4t(f[cur ^ 1], Ws + ((kq + 1) * 16 + kl) * LDW + cl);
        }
        if constexpr (A16) { mma16816h(acc[et], xa[xcur], f[cur][0], f[cur][1]); mma16816h(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]); }
        else { mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]); mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]); }
      }
    }
  }
  // the accumulators through the warp's own Xs rows (only it read them), 64 f32 columns at a time
  float* Ys = reinterpret_cast<float*>(Xs + warp * 16 * LDX);
  constexpr int LDY = C / 2 + 4;
  static_assert(16 * LDY * 4 <= 16 * LDX * 2, "a half of the warp's accumulators fits in its rows");
  __syncwarp();
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
    for (int e8 = 0; e8 < NT / 2; ++e8) {
      int et = hh * (NT / 2) + e8, c = e8 * 8 + tig * 2;
      if constexpr (A16) {
        *reinterpret_cast<float2*>(Ys + g * LDY + c) = __half22float2(asH2(acc[et][0]));
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = __half22float2(asH2(acc[et][1]));
      } else {
        *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < EP; ++i) {
      if (pe[i] == ~0u) continue;
      int rl = i * LPR + rl0;
      float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl0), v;
      if constexpr (PF) v = pv[hh][i];
      else {
        const float2 lo = zs::unpack<PT>(&pv[hh][i].x), hi = zs::unpack<PT>(&pv[hh][i].y);
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
      }
      if (ob) {
        float4 b4 = *reinterpret_cast<const float4*>(ob + hh * (C / 2) + cl0);
        a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
      }
      v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
      pairSt4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0, v);
    }
    __syncwarp();
  }
}
// gridOutK kept resident: a block stages the weight ONCE and walks the row tiles blockIdx.x, + gridDim.x, ... - the
// grid as many blocks as the card seats at once, where a block a tile restaged 35 KB of weight for every 17 KB of rows
// and a call's time stepped with the count of waves. XST 2: the next tile's rows in flight behind this tile's GEMM
template <int C, int WARPS, class PT, int XST, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB)
gridOutPK(const half* __restrict__ gathered, const half* __restrict__ Wout,
    float* __restrict__ pair, int n, size_t q0, size_t rows, bool tr, const float* __restrict__ ob) {
  constexpr int WD = C, R = 16 * WARPS, NTH = 32 * WARPS, LDX = WD + 8, LDW = C + 8, KS = WD / 16, NT = C / 8;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t tiles = (rows + R - 1) / R, nb = gridDim.x;
  {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < WD * (C / 8) / NTH; ++it) {
      int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
  }
  auto issueX = [&](size_t tile, int st) {
    half* Xd = Ws + WD * LDW + st * R * LDX;
    const size_t row0 = tile * R;
    const int r0_ = (int)threadIdx.x / (WD / 8), c0 = ((int)threadIdx.x % (WD / 8)) * 8;
#pragma unroll
    for (int it = 0; it < R * (WD / 8) / NTH; ++it) {
      int r = r0_ + it * (NTH / (WD / 8));
      size_t q = row0 + r;
      cpAsync16(Xd + r * LDX + c0, gathered + (q < rows ? q : 0) * WD + c0, q < rows);
    }
    cpCommit();
  };
  issueX(blockIdx.x, 0);
  constexpr int EP = 16 * (C / 2) / 4 / 32, LPR = 32 / (C / 8);
  static_assert(C == 64 || C == 128, "the epilogue is laid out for C 64 or 128");
  const int rl0 = lane / (C / 8), cl0 = (lane % (C / 8)) * 4;
  constexpr bool PF = std::is_same_v<PT, float>;
  using PV = std::conditional_t<PF, float4, uint2>;
  constexpr bool A16 = LF_ACC16 && !PF;
  using AT = std::conditional_t<A16, uint32_t, float>;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  int st = 0;
  for (size_t tile = blockIdx.x; tile < tiles; tile += nb) {
    const bool more = tile + nb < tiles;
    half* Xs = Ws + WD * LDW + st * R * LDX;
    const size_t row0 = tile * R;
    if constexpr (XST == 2) { if (more) issueX(tile + nb, st ^ 1); }
    unsigned pe[EP]; PV pv[2][EP];
#pragma unroll
    for (int i = 0; i < EP; ++i) {
      size_t q = row0 + warp * 16 + i * LPR + rl0;
      if (q < rows) {
        unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;
        pe[i] = tr ? (Q - a * (unsigned)n) * (unsigned)n + a : Q;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          if constexpr (PF) pv[hh][i] = pairLd4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0);
          else pv[hh][i] = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + (size_t)pe[i] * C + hh * (C / 2) + cl0);
        }
      } else pe[i] = ~0u;
    }
    if constexpr (XST == 2) { if (more) { cpWait<1>(); } else { cpWait<0>(); } }
    else { cpWait<0>(); }
    __syncthreads();
    AT acc[NT][A16 ? 2 : 4] = {};
    {
      uint32_t xa[2][4], f[2][4];
      ldsm4(xa[0], Xs + (warp * 16 + (lane & 15)) * LDX + (lane >> 4) * 8);
      ldsm4t(f[0], Ws + kl * LDW + cl);
#pragma unroll
      for (int kq = 0; kq < KS; ++kq) {
        const int xcur = kq & 1;
#pragma unroll
        for (int et = 0; et < NT; et += 2) {
          const int cur = (et >> 1) & 1;
          if (et + 2 < NT) { ldsm4t(f[cur ^ 1], Ws + (kq * 16 + kl) * LDW + (et + 2) * 8 + cl); }
          else if (kq + 1 < KS) {
            ldsm4(xa[xcur ^ 1], Xs + (warp * 16 + (lane & 15)) * LDX + (kq + 1) * 16 + (lane >> 4) * 8);
            ldsm4t(f[cur ^ 1], Ws + ((kq + 1) * 16 + kl) * LDW + cl);
          }
          if constexpr (A16) { mma16816h(acc[et], xa[xcur], f[cur][0], f[cur][1]); mma16816h(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]); }
          else { mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]); mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]); }
        }
      }
    }
    float* Ys = reinterpret_cast<float*>(Xs + warp * 16 * LDX);
    constexpr int LDY = C / 2 + 4;
    static_assert(16 * LDY * 4 <= 16 * LDX * 2, "a half of the warp's accumulators fits in its rows");
    __syncwarp();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
#pragma unroll
      for (int e8 = 0; e8 < NT / 2; ++e8) {
        int et = hh * (NT / 2) + e8, c = e8 * 8 + tig * 2;
        if constexpr (A16) {
          *reinterpret_cast<float2*>(Ys + g * LDY + c) = __half22float2(asH2(acc[et][0]));
          *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = __half22float2(asH2(acc[et][1]));
        } else {
          *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[et][0], acc[et][1]);
          *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[et][2], acc[et][3]);
        }
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < EP; ++i) {
        if (pe[i] == ~0u) continue;
        int rl = i * LPR + rl0;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl0), v;
        if constexpr (PF) { v = pv[hh][i]; }
        else {
          const float2 lo = zs::unpack<PT>(&pv[hh][i].x), hi = zs::unpack<PT>(&pv[hh][i].y);
          v = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        if (ob) {
          float4 b4 = *reinterpret_cast<const float4*>(ob + hh * (C / 2) + cl0);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
        pairSt4<PT>(pair, (size_t)pe[i] * C + hh * (C / 2) + cl0, v);
      }
      __syncwarp();
    }
    if (more) {
      __syncthreads();
      if constexpr (XST == 2) { st ^= 1; } else { issueX(tile + nb, 0); }
    }
  }
}
template <int C, int NQ, int RW, int SETS, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
gridInSK(const float* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const half* __restrict__ Wq, half* __restrict__ out, int n, size_t rows, bool tr, const half* __restrict__ Wb,
    half* __restrict__ bias, int heads, int stride, const float* __restrict__ qb, bool swap) {
  constexpr int NC = 32, WARPS = RW * SETS, R = 16 * RW, NTH = 32 * WARPS, NTS = 32 * RW, LDX = C + 8, LDY = NC + 8, KS = C / 16;
  constexpr size_t STAGE = (size_t)C * NC * 2, XB = (size_t)R * LDX * 2;
  constexpr int chunks = NQ / NC, steps = chunks / SETS;
  static_assert(chunks % SETS == 0 && steps % 2 == 0 && (C * (NC / 8)) % NTS == 0 && (C * 2) % NTS == 0 && R % WARPS == 0, "whole chunks a set, whole pieces a thread");
  static_assert((size_t)C * 24 * 2 <= STAGE, "the bias projection fits a stage");
  auto sw = [](int k, int c) { return stageSw<NC>(k, c); };
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW, tix = (int)threadIdx.x - set * NTS;
  half* Xs = (half*)smem;
  auto Wst = [&](int s) { return (half*)(smem + XB + (set * 2 + s) * STAGE); };
  half* Ys = (half*)(gridInSTail<C, NQ, RW, SETS>() <= XB ? smem : smem + XB + SETS * 2 * STAGE) + warp * 16 * LDY;
  half* Wbs = (half*)(smem + XB);                                   // set 0's stage 0, idle in its last step
  const size_t row0 = (size_t)blockIdx.x * R;
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= rows) return SIZE_MAX;
    if (!tr) return q;
    unsigned u = (unsigned)q, a = u / (unsigned)n;
    return (size_t)(u - a * (unsigned)n) * n + a;
  };
  constexpr int ITER = C * (NC / 8) / NTS;
  const int k0 = tix / (NC / 8), c0 = (tix % (NC / 8)) * 8;
  auto issue = [&](int j, int st) {
    half* w = Wst(st);
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int k = k0 + it * (NTS / (NC / 8));
      cpAsync16(w + sw(k, c0), Wq + (size_t)k * NQ + j * NC + c0, true);
    }
    cpCommit();
  };
  issue(set, 0);
  lnRowsToShared<C, R, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) { ldsm4(xa[ks], Xs + (rw * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8); }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int r_base = lane / (NC / 8), c_out = (lane % (NC / 8)) * 8;
  for (int it = 0; it < steps; ++it) {
    const int j = it * SETS + set, st = it & 1;
    const bool gate = j * NC >= 3 * (NQ / 4);
    float2 qbv[NC / 8];
    if (qb && gate) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) { qbv[nt] = __ldg(reinterpret_cast<const float2*>(qb + j * NC + nt * 8 + tig * 2)); }
    }
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) { issue(j + SETS, st ^ 1); }
    else if (bias && set == 0) {
#pragma unroll
      for (int i = 0; i < C * 2 / NTS; ++i) {
        const int t = i * NTS + tix, k = t / 2, c = (t % 2) * 8;
        cpAsync16(Wbs + k * 24 + c, Wb + (size_t)k * 16 + c, true);
      }
      cpCommit();
    }
    const half* w = Wst(st);
    float acc[NC / 8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < NC / 16; ++n2) {
        const int cur = (ks * (NC / 16) + n2) & 1;
        if (n2 + 1 < NC / 16) { ldsm4t(f[cur ^ 1], w + sw(ks * 16 + kl, (n2 + 1) * 16 + cl)); }
        else if (ks + 1 < KS) { ldsm4t(f[cur ^ 1], w + sw((ks + 1) * 16 + kl, cl)); }
        mma16816(acc[2 * n2], xa[ks], f[cur][0], f[cur][1]);
        mma16816(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (qb && gate) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] += qbv[nt].x; acc[nt][1] += qbv[nt].y; acc[nt][2] += qbv[nt].x; acc[nt][3] += qbv[nt].y; }
    }
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      *reinterpret_cast<half2*>(Ys + g * LDY + c) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(Ys + (g + 8) * LDY + c) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 16 * (NC / 8) / 32; ++i) {
      const int r = i * (32 / (NC / 8)) + r_base;
      const size_t row = row0 + rw * 16 + r;
      if (row < rows) { *reinterpret_cast<uint4*>(out + row * NQ + j * NC + c_out) = *reinterpret_cast<const uint4*>(Ys + r * LDY + c_out); }
    }
    __syncwarp();
  }
  if (!bias) return;
  cpWait<0>();
  __syncthreads();
  if (set != 0) return;
  float acc[4] = {};
  {
    uint32_t f[2][4];
    ldsm4t(f[0], Wbs + kl * 24 + cl);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) { ldsm4t(f[cur ^ 1], Wbs + ((ks + 1) * 16 + kl) * 24 + cl); }
      mma16816(acc, xa[ks], f[cur][0], f[cur][1]);
    }
  }
  if (swap == tr) {
    const int h0 = tig * 2;
    Ys[h0 * 20 + g] = __float2half(LOG2E * acc[0]);
    Ys[(h0 + 1) * 20 + g] = __float2half(LOG2E * acc[1]);
    Ys[h0 * 20 + g + 8] = __float2half(LOG2E * acc[2]);
    Ys[(h0 + 1) * 20 + g + 8] = __float2half(LOG2E * acc[3]);
    __syncwarp();
    const int r = lane & 15;
    const size_t q = row0 + rw * 16 + r;
    if (q < rows) {
      const unsigned Q = (unsigned)q, qa = Q / (unsigned)n, qc = Q - qa * (unsigned)n;
      const size_t base = (size_t)qa * stride + qc, hStep = (size_t)n * stride;
      for (int h = lane >> 4; h < heads; h += 2) { bias[h * hStep + base] = Ys[h * 20 + r]; }
    }
  } else {
    // (the bias in the other order of the pair than the rows read: element by element, as gridInK)
#pragma unroll
    for (int half8 = 0; half8 < 2; ++half8) {
      const size_t q = row0 + rw * 16 + g + half8 * 8;
      if (q >= rows) continue;
      const unsigned Q = (unsigned)q, qa = Q / (unsigned)n, qc = Q - qa * (unsigned)n;
      const unsigned a = tr ? qc : qa, b = tr ? qa : qc;
      const size_t i = swap ? b : a, jj = swap ? a : b;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int h = tig * 2 + e;
        if (h < heads) { bias[((size_t)h * n + i) * stride + jj] = __float2half(LOG2E * acc[half8 * 2 + e]); }
      }
    }
  }
}
template <int C, int RW, int SETS, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
gridOutSK(const half* __restrict__ gathered, const half* __restrict__ Wout, float* __restrict__ pair, int n, size_t rows,
          bool tr, const float* __restrict__ ob) {
  constexpr int WARPS = RW * SETS, R = 16 * RW, NTH = 32 * WARPS, LDX = C + 8, LDW = C + 8, KS = C / 16;
  constexpr int CS = C / SETS, NTC = CS / 8, LDY = CS + 4;
  static_assert(C == 128 && NTC % 2 == 0 && (C * (C / 8)) % NTH == 0 && (R * (C / 8)) % NTH == 0, "whole pieces a thread");
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ws = (half*)smem; half* Xs = Ws + C * LDW;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW;
  float* Ys = (float*)(Xs + R * LDX) + warp * 16 * LDY;
  const size_t row0 = (size_t)blockIdx.x * R;
  {
    const int k0 = (int)threadIdx.x / (C / 8), c0 = ((int)threadIdx.x % (C / 8)) * 8;
#pragma unroll
    for (int it = 0; it < C * (C / 8) / NTH; ++it) {
      const int k = k0 + it * (NTH / (C / 8));
      cpAsync16(Ws + k * LDW + c0, Wout + (size_t)k * C + c0, true);
    }
#pragma unroll
    for (int it = 0; it < R * (C / 8) / NTH; ++it) {
      const int r = k0 + it * (NTH / (C / 8));
      const size_t q = row0 + r;
      cpAsync16(Xs + r * LDX + c0, gathered + (q < rows ? q : 0) * C + c0, q < rows);
    }
    cpCommit();
  }
  constexpr int LR = CS / 4, RPI = 32 / LR, EP = 16 / RPI;
  constexpr bool PF = std::is_same_v<PT, float>;
  using PV = std::conditional_t<PF, float4, uint2>;
  const int ec = set * CS + (lane % LR) * 4;
  unsigned pe[EP]; PV pv[EP];
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    const size_t q = row0 + rw * 16 + i * RPI + lane / LR;
    if (q < rows) {
      const unsigned Q = (unsigned)q, a = Q / (unsigned)n;
      pe[i] = tr ? (Q - a * (unsigned)n) * (unsigned)n + a : Q;
      if constexpr (PF) { pv[i] = pairLd4<PT>(pair, (size_t)pe[i] * C + ec); }
      else { pv[i] = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(pair) + (size_t)pe[i] * C + ec); }
    } else { pe[i] = ~0u; }
  }
  cpWait<0>();
  __syncthreads();
  float acc[NTC][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8, wc = set * CS + cl;
  {
    uint32_t xa[2][4], f[2][4];
    ldsm4(xa[0], Xs + (rw * 16 + (lane & 15)) * LDX + cl);
    ldsm4t(f[0], Ws + kl * LDW + wc);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int xcur = ks & 1;
#pragma unroll
      for (int et = 0; et < NTC; et += 2) {
        const int cur = (et >> 1) & 1;
        if (et + 2 < NTC) { ldsm4t(f[cur ^ 1], Ws + (ks * 16 + kl) * LDW + (et + 2) * 8 + wc); }
        else if (ks + 1 < KS) {
          ldsm4(xa[xcur ^ 1], Xs + (rw * 16 + (lane & 15)) * LDX + (ks + 1) * 16 + cl);
          ldsm4t(f[cur ^ 1], Ws + ((ks + 1) * 16 + kl) * LDW + wc);
        }
        mma16816(acc[et], xa[xcur], f[cur][0], f[cur][1]);
        mma16816(acc[et + 1], xa[xcur], f[cur][2], f[cur][3]);
      }
    }
  }
#pragma unroll
  for (int e8 = 0; e8 < NTC; ++e8) {
    const int c = e8 * 8 + tig * 2;
    *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[e8][0], acc[e8][1]);
    *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[e8][2], acc[e8][3]);
  }
  __syncwarp();
#pragma unroll
  for (int i = 0; i < EP; ++i) {
    if (pe[i] == ~0u) continue;
    const int rl = i * RPI + lane / LR;
    float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + (lane % LR) * 4), v;
    if constexpr (PF) { v = pv[i]; }
    else {
      const float2 lo = zs::unpack<PT>(&pv[i].x), hi = zs::unpack<PT>(&pv[i].y);
      v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    if (ob) {
      const float4 b4 = *reinterpret_cast<const float4*>(ob + ec);
      a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
    }
    v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
    pairSt4<PT>(pair, (size_t)pe[i] * C + ec, v);
  }
}
