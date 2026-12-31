// fusedtransition_kernels.cuh - kernel bodies: fusedTransitionK fusedTransitionSK fusedTransitionSplitK. Only their own unit includes this file.
#pragma once
#include "fusedtransition_dev.cuh"
// RELU: AlphaFold 2's transition - x += ReLU(LN(x) W1 + b1) W2 + b2, W1 [C][I] (one half, not SwiGLU's two);
// without it the kernel is AF3's. MT: 16-row tiles a warp - at 2 every weight fragment read from shared
// memory feeds two MMAs instead of one (the kernel is bound by those reads at MT 1); NC: intermediate
// columns a chunk (16 keeps MT 2's registers in bounds)
// NST 1: ONE weight stage, a barrier before each chunk's store into it - for a T4, whose register-staged prefetch (LF_REG_STAGES)
// holds the next chunk in registers anyway: the second stage was 12 KB that kept its 64 KB SM to ONE block (4 warps)
template <int C, int WARPS, bool RELU, int MT, int NC, class PT, int NST,
          int MINB>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, (C == 64 && WARPS == 4 && MT == 1 && NC == 16) ? 3 : 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
fusedTransitionK(float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ W1t, const half* __restrict__ W2, size_t rows, int I,
    const float* __restrict__ b1, const float* __restrict__ b2) {
  constexpr int FT_ROWS = 16 * WARPS * MT, NTH = 32 * WARPS;
  constexpr int LDX = C + 8, KS = C / 16, NT = C / 8;
  constexpr size_t STAGE = ftStage<C, NC, RELU>();
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;                                    // [FT_ROWS][LDX]
  unsigned char* stages = smem + (size_t)FT_ROWS * LDX * 2;
  auto W1a = [&](int s) { return (half*)(stages + s * STAGE); };
  auto W1b = [&](int s) { return W1a(s) + (RELU ? 0 : C * NC); };
  auto W2s = [&](int s) { return W1b(s) + C * NC; };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  size_t row0 = (size_t)blockIdx.x * FT_ROWS;
  int chunks = I / NC;
  constexpr int IT1 = (C * (NC / 8) + NTH - 1) / NTH, IT2 = (NC * (C / 8) + NTH - 1) / NTH;
  static_assert((NTH / (NC / 8)) % 8 == 0 && (NTH / (C / 8)) % 8 == 0, "stage row steps preserve swizzle bits");
  const int k0_1 = (int)threadIdx.x / (NC / 8), c0_1 = ((int)threadIdx.x % (NC / 8)) * 8, sw1 = stageSw<NC>(k0_1, c0_1);
  const int k0_2 = (int)threadIdx.x / (C / 8), c0_2 = ((int)threadIdx.x % (C / 8)) * 8, sw2 = w2Sw<C>(k0_2, c0_2);
  auto stage = [&](int j, int st, auto&& op) {
    half *a = W1a(st) + sw1, *b = W1b(st) + sw1, *w2 = W2s(st) + sw2;
    const half* src1 = W1t + ((size_t)j * C + k0_1) * NC + c0_1;
    const half* src2 = W2 + (size_t)(j * NC + k0_2) * C + c0_2;
#pragma unroll
    for (int it = 0; it < IT1; ++it) {                            // W1 rows k, NC columns each half
      if ((C * (NC / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= C * (NC / 8)) break;
      int off = it * (NTH / (NC / 8)) * NC;
      const half* src = src1 + off;
      op(it, a + off, src);
      if constexpr (!RELU) op(IT1 + it, b + off, src + (size_t)C * I);
    }
#pragma unroll
    for (int it = 0; it < IT2; ++it) {                            // W2 rows j*NC .. , all C columns
      if ((NC * (C / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= NC * (C / 8)) break;
      int off = it * (NTH / (C / 8)) * C;
      op(2 * IT1 + it, w2 + off, src2 + off);
    }
  };
  auto issue = [&](int j, int st) { stage(j, st, [](int, half* d, const half* s) { cpAsync16(d, s, true); }); cpCommit(); };
#if LF_REG_STAGES
  RegStage<2 * IT1 + IT2> next;       // (sm_75: the next chunk's weights held in registers across this chunk)
#endif
  issue(0, 0);
  // LayerNorm, a warp a row (C / 32 floats a lane), into shared memory as f16
  lnRowsToShared<C, FT_ROWS, WARPS, PT, (!RELU && C == 64)>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                                    lnScale, lnOffset, Xs, LDX, warp, lane);
#if !LF_REG_STAGES
  cpWait<0>();
#endif
  __syncthreads();
#if !LF_REG_STAGES
  if (NST == 2 && 1 < chunks) issue(1, 1);
#endif
  uint32_t xa[MT][KS][4];
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
      ldsm4(xa[m][ks], Xs + ((warp * MT + m) * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  }
  // (LF_ACC16, AF2's ReLU form at one tile a warp: the 16 x C output accumulated in f16 over the I-wide intermediate -
  // 32 registers where f32 took 64, four blocks an SM where three fit)
  constexpr bool A16 = LF_ACC16 && RELU && MT == 1 && C == 128;
  using AT = std::conditional_t<A16, uint32_t, float>;
  AT acc[MT][NT][A16 ? 2 : 4] = {};
  for (int j = 0; j < chunks; ++j) {
    int st = NST == 1 ? 0 : j & 1;
    // chunk j has landed; the barrier also says every warp is done with the stage the next issue
    // overwrites (chunk j - 1's), so one barrier a chunk
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, st ^ 1, [&](int i, half*, const half* src) { next.load(i, src); });
    __syncthreads();
#else
    if (j > 0) {
      cpWait<0>();
      __syncthreads();
      if (NST == 2 && j + 1 < chunks) issue(j + 1, st ^ 1);
    }
#endif
    const half *a = W1a(st), *b = W1b(st), *w2 = W2s(st);
    float2 b1v[NC / 8];
    if constexpr (RELU) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) b1v[nt] = *reinterpret_cast<const float2*>(b1 + j * NC + nt * 8 + tig * 2);
    }
    float ha[MT][NC / 8][4] = {}, hb[MT][NC / 8][4] = {};
    constexpr int N2 = NC / 16, STEPS1 = KS * N2;
    const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
    if constexpr (MT == 1) {
      uint32_t fa[2][4], fb[2][4];
      ldsm4t(fa[0], a + stageSw<NC>(kl, cl));
      if constexpr (!RELU) ldsm4t(fb[0], b + stageSw<NC>(kl, cl));
#pragma unroll
      for (int s = 0; s < STEPS1; ++s) {
        const int cur = s & 1, ks = s / N2, n2 = s % N2;
        if (s + 1 < STEPS1) {
          const int nks = (s + 1) / N2, nn2 = (s + 1) % N2;
          ldsm4t(fa[cur ^ 1], a + stageSw<NC>(nks * 16 + kl, nn2 * 16 + cl));
          if constexpr (!RELU) ldsm4t(fb[cur ^ 1], b + stageSw<NC>(nks * 16 + kl, nn2 * 16 + cl));
        }
        mma16816(ha[0][2 * n2], xa[0][ks], fa[cur][0], fa[cur][1]); mma16816(ha[0][2 * n2 + 1], xa[0][ks], fa[cur][2], fa[cur][3]);
        if constexpr (!RELU) {
          mma16816(hb[0][2 * n2], xa[0][ks], fb[cur][0], fb[cur][1]); mma16816(hb[0][2 * n2 + 1], xa[0][ks], fb[cur][2], fb[cur][3]);
        }
      }
    } else {
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < N2; ++n2) {
          uint32_t fa[4], fb[4];
          ldsm4t(fa, a + stageSw<NC>(ks * 16 + kl, n2 * 16 + cl));
          if constexpr (!RELU) ldsm4t(fb, b + stageSw<NC>(ks * 16 + kl, n2 * 16 + cl));
#pragma unroll
          for (int m = 0; m < MT; ++m) { mma16816(ha[m][2 * n2], xa[m][ks], fa[0], fa[1]); mma16816(ha[m][2 * n2 + 1], xa[m][ks], fa[2], fa[3]); }
          if constexpr (!RELU) {
#pragma unroll
            for (int m = 0; m < MT; ++m) { mma16816(hb[m][2 * n2], xa[m][ks], fb[0], fb[1]); mma16816(hb[m][2 * n2 + 1], xa[m][ks], fb[2], fb[3]); }
          }
        }
      }
    }
    // SwiGLU in f32, straight into the second GEMM's A fragments
#pragma unroll
    for (int t = 0; t < NC / 16; ++t) {
      uint32_t vb[2][4];
      if constexpr (MT == 1) ldsm4t(vb[0], w2 + w2Sw<C>(t * 16 + kl, cl));
      uint32_t pa[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        auto gate = [&](int nt, int e) {
          if constexpr (RELU) return fmaxf(ha[m][nt][e] + ((e & 1) ? b1v[nt].y : b1v[nt].x), 0.f);
          else { float v = ha[m][nt][e]; return v * sigmH(v) * hb[m][nt][e]; }   // packed to f16 next
        };
        pa[m][0] = pack2(gate(2 * t, 0), gate(2 * t, 1)); pa[m][1] = pack2(gate(2 * t, 2), gate(2 * t, 3));
        pa[m][2] = pack2(gate(2 * t + 1, 0), gate(2 * t + 1, 1)); pa[m][3] = pack2(gate(2 * t + 1, 2), gate(2 * t + 1, 3));
      }
      if constexpr (MT == 1) {
#pragma unroll
        for (int et = 0; et < NT; et += 2) {
          const int cur = (et >> 1) & 1;
          if (et + 2 < NT) ldsm4t(vb[cur ^ 1], w2 + w2Sw<C>(t * 16 + kl, (et + 2) * 8 + cl));
          if constexpr (A16) { mma16816h(acc[0][et], pa[0], vb[cur][0], vb[cur][1]); mma16816h(acc[0][et + 1], pa[0], vb[cur][2], vb[cur][3]); }
          else { mma16816(acc[0][et], pa[0], vb[cur][0], vb[cur][1]); mma16816(acc[0][et + 1], pa[0], vb[cur][2], vb[cur][3]); }
        }
      } else {
#pragma unroll
        for (int et = 0; et < NT; et += 2) {
          uint32_t vb[4];
          ldsm4t(vb, w2 + w2Sw<C>(t * 16 + kl, et * 8 + cl));
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            if constexpr (A16) { mma16816h(acc[m][et], pa[m], vb[0], vb[1]); mma16816h(acc[m][et + 1], pa[m], vb[2], vb[3]); }
            else { mma16816(acc[m][et], pa[m], vb[0], vb[1]); mma16816(acc[m][et + 1], pa[m], vb[2], vb[3]); }
          }
        }
      }
    }
    if constexpr (NST == 1) __syncthreads();      // (every warp done with the one stage before the next chunk takes it)
#if LF_REG_STAGES
    if (j + 1 < chunks) stage(j + 1, NST == 1 ? 0 : st ^ 1, [&](int i, half* d, const half*) { next.store(i, d); });
#else
    if (NST == 1 && j + 1 < chunks) issue(j + 1, 0);
#endif
  }
  // the residual, through the warp's own Xs rows (only it read them, as its A fragments; the loop's
  // barriers are behind every warp) 64 f32 columns at a time, so the read-modify-write is 16 bytes a lane
  // of whole rows, where a fragment's layout was 8 bytes in each of 8 rows
  constexpr int RW = 16 * MT, LDY = C / 2 + 4, LPR = 32 / (C / 8);
  static_assert((C == 64 || C == 128) && RW * LDY * 4 <= RW * LDX * 2, "a half of the warp's accumulators fits in its rows");
  float* Ys = reinterpret_cast<float*>(Xs + warp * RW * LDX);
  const int rl0 = lane / (C / 8), cl = (lane % (C / 8)) * 4;
  const size_t baseRow = row0 + warp * RW + rl0;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = hh * (C / 2) + cl;
    float4 pv[MT == 1 ? RW / LPR : 1];
    if constexpr (MT == 1) {
#pragma unroll
      for (int i = 0; i < RW / LPR; ++i) {
        size_t row = baseRow + i * LPR;
        if (row < rows) pv[i] = pairLd4<PT>(x, row * C + c);
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
      for (int e8 = 0; e8 < NT / 2; ++e8) {
        int et = hh * (NT / 2) + e8, c8 = e8 * 8 + tig * 2;
        if constexpr (A16) {
          *reinterpret_cast<float2*>(Ys + (m * 16 + g) * LDY + c8) = __half22float2(asH2(acc[m][et][0]));
          *reinterpret_cast<float2*>(Ys + (m * 16 + g + 8) * LDY + c8) = __half22float2(asH2(acc[m][et][1]));
        } else {
          *reinterpret_cast<float2*>(Ys + (m * 16 + g) * LDY + c8) = make_float2(acc[m][et][0], acc[m][et][1]);
          *reinterpret_cast<float2*>(Ys + (m * 16 + g + 8) * LDY + c8) = make_float2(acc[m][et][2], acc[m][et][3]);
        }
      }
    }
    __syncwarp();
    if constexpr (MT == 1) {
#pragma unroll
      for (int i = 0; i < RW / LPR; ++i) {
        size_t row = baseRow + i * LPR;
        if (row >= rows) continue;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + (rl0 + i * LPR) * LDY + cl);
        float4 v = pv[i];
        if constexpr (RELU) {
          float4 b4 = *reinterpret_cast<const float4*>(b2 + c);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w; pairSt4<PT>(x, row * C + c, v);
      }
    } else {
#pragma unroll
      for (int i = 0; i < RW / LPR; ++i) {
        size_t row = baseRow + i * LPR;
        if (row >= rows) continue;
        float4 a4 = *reinterpret_cast<const float4*>(Ys + (rl0 + i * LPR) * LDY + cl);
        float4 v = pairLd4<PT>(x, row * C + c);
        if constexpr (RELU) {
          float4 b4 = *reinterpret_cast<const float4*>(b2 + c);
          a4.x += b4.x; a4.y += b4.y; a4.z += b4.z; a4.w += b4.w;
        }
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w; pairSt4<PT>(x, row * C + c, v);
      }
    }
    if (hh == 0) __syncwarp();
  }
}
// RELU false: AF3's SwiGLU form - W1's two halves, no biases, the sets' sums accumulated and handed over in f32
template <int C, int RW, int SETS, class PT, bool RELU>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
fusedTransitionSK(float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
    const half* __restrict__ W1t, const half* __restrict__ W2, size_t rows, int I,
    const float* __restrict__ b1, const float* __restrict__ b2) {
  constexpr int NC = 16, WARPS = RW * SETS, R = 16 * RW, NTS = 32 * RW, LDX = C + 8, KS = C / 16, NT = C / 8, LDY = C / 2 + 4;
  constexpr size_t STAGE = ftStage<C, NC, RELU>(), XB = (size_t)R * LDX * 2;
  static_assert(C == 128 && (C * (NC / 8)) % NTS == 0 && (NC * (C / 8)) % NTS == 0 && R % WARPS == 0, "whole pieces a thread, whole rows a warp");
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int rw = warp % RW, set = warp / RW, tix = (int)threadIdx.x - set * NTS;
  half* Xs = (half*)smem;
  auto W1a = [&](int s) { return (half*)(smem + XB + (set * 2 + s) * STAGE); };
  auto W1b = [&](int s) { return W1a(s) + (RELU ? 0 : C * NC); };
  auto W2s = [&](int s) { return W1b(s) + C * NC; };
  constexpr bool A16 = LF_ACC16 && RELU;
  using YT = std::conditional_t<A16, half, float>;
  YT* Y = (YT*)(ftSTail<C, RW, SETS, RELU>() <= XB ? smem : smem + XB + SETS * 2 * STAGE);      // [WARPS][16][LDY]
  const size_t row0 = (size_t)blockIdx.x * R;
  const int steps = I / NC / SETS;
  constexpr int IT1 = C * (NC / 8) / NTS, IT2 = NC * (C / 8) / NTS;
  const int k0_1 = tix / (NC / 8), c0_1 = (tix % (NC / 8)) * 8, sw1 = stageSw<NC>(k0_1, c0_1);
  const int k0_2 = tix / (C / 8), c0_2 = (tix % (C / 8)) * 8, sw2 = w2Sw<C>(k0_2, c0_2);
  auto issue = [&](int j, int st) {
    half *a = W1a(st) + sw1, *w2 = W2s(st) + sw2;
    const half* src1 = W1t + ((size_t)j * C + k0_1) * NC + c0_1;
    const half* src2 = W2 + (size_t)(j * NC + k0_2) * C + c0_2;
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int off = it * (NTS / (NC / 8)) * NC;
      cpAsync16(a + off, src1 + off, true);
      if constexpr (!RELU) { cpAsync16(W1b(st) + sw1 + off, src1 + off + (size_t)C * I, true); }
    }
#pragma unroll
    for (int it = 0; it < IT2; ++it) { const int off = it * (NTS / (C / 8)) * C; cpAsync16(w2 + off, src2 + off, true); }
    cpCommit();
  };
  issue(set, 0);
  lnRowsToShared<C, R, WARPS, PT>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; }, lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) { ldsm4(xa[ks], Xs + (rw * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8); }
  using AT = std::conditional_t<A16, uint32_t, float>;
  AT acc[NT][A16 ? 2 : 4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int it = 0; it < steps; ++it) {
    const int j = it * SETS + set, st = it & 1;
    float2 b1v[NC / 8];
    if constexpr (RELU) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) { b1v[nt] = __ldg(reinterpret_cast<const float2*>(b1 + j * NC + nt * 8 + tig * 2)); }
    }
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) { issue(j + SETS, st ^ 1); }
    const half *a = W1a(st), *bw = W1b(st), *w2 = W2s(st);
    float ha[NC / 8][4] = {}, hb[NC / 8][4] = {};
    {
      uint32_t fa[2][4], fb[2][4];
      ldsm4t(fa[0], a + stageSw<NC>(kl, cl));
      if constexpr (!RELU) { ldsm4t(fb[0], bw + stageSw<NC>(kl, cl)); }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const int cur = ks & 1;
        if (ks + 1 < KS) {
          ldsm4t(fa[cur ^ 1], a + stageSw<NC>((ks + 1) * 16 + kl, cl));
          if constexpr (!RELU) { ldsm4t(fb[cur ^ 1], bw + stageSw<NC>((ks + 1) * 16 + kl, cl)); }
        }
        mma16816(ha[0], xa[ks], fa[cur][0], fa[cur][1]); mma16816(ha[1], xa[ks], fa[cur][2], fa[cur][3]);
        if constexpr (!RELU) { mma16816(hb[0], xa[ks], fb[cur][0], fb[cur][1]); mma16816(hb[1], xa[ks], fb[cur][2], fb[cur][3]); }
      }
    }
    auto relu = [&](int nt, int e) {
      if constexpr (RELU) { return fmaxf(ha[nt][e] + ((e & 1) ? b1v[nt].y : b1v[nt].x), 0.f); }
      else { const float v = ha[nt][e]; return v * sigmH(v) * hb[nt][e]; }
    };
    uint32_t pa[4];
    pa[0] = pack2(relu(0, 0), relu(0, 1)); pa[1] = pack2(relu(0, 2), relu(0, 3));
    pa[2] = pack2(relu(1, 0), relu(1, 1)); pa[3] = pack2(relu(1, 2), relu(1, 3));
    uint32_t vb[2][4];
    ldsm4t(vb[0], w2 + w2Sw<C>(kl, cl));
#pragma unroll
    for (int et = 0; et < NT; et += 2) {
      const int cur = (et >> 1) & 1;
      if (et + 2 < NT) { ldsm4t(vb[cur ^ 1], w2 + w2Sw<C>(kl, (et + 2) * 8 + cl)); }
      if constexpr (A16) { mma16816h(acc[et], pa, vb[cur][0], vb[cur][1]); mma16816h(acc[et + 1], pa, vb[cur][2], vb[cur][3]); }
      else { mma16816(acc[et], pa, vb[cur][0], vb[cur][1]); mma16816(acc[et + 1], pa, vb[cur][2], vb[cur][3]); }
    }
  }
  // every set's sums a half of the columns at a time through Y; set 0's warps add them, the bias and the residual
  constexpr int LPR = 32 / (C / 8);
  const int rl0 = lane / (C / 8), c4 = (lane % (C / 8)) * 4;
  const size_t baseRow = row0 + rw * 16 + rl0;
  YT* Yw = Y + warp * 16 * LDY;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int c = hh * (C / 2) + c4;
    float4 pv[16 / LPR];
    if (set == 0) {
#pragma unroll
      for (int i = 0; i < 16 / LPR; ++i) {
        const size_t row = baseRow + i * LPR;
        if (row < rows) { pv[i] = pairLd4<PT>(x, row * C + c); }
      }
    }
    __syncthreads();                         // (the stages, or the half before, are read)
#pragma unroll
    for (int e8 = 0; e8 < NT / 2; ++e8) {
      const int et = hh * (NT / 2) + e8, c8 = e8 * 8 + tig * 2;
      if constexpr (A16) {
        *reinterpret_cast<uint32_t*>(Yw + g * LDY + c8) = acc[et][0];
        *reinterpret_cast<uint32_t*>(Yw + (g + 8) * LDY + c8) = acc[et][1];
      } else {
        *reinterpret_cast<float2*>(Yw + g * LDY + c8) = make_float2(acc[et][0], acc[et][1]);
        *reinterpret_cast<float2*>(Yw + (g + 8) * LDY + c8) = make_float2(acc[et][2], acc[et][3]);
      }
    }
    __syncthreads();
    if (set == 0) {
      const float4 b4 = b2 ? *reinterpret_cast<const float4*>(b2 + c) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int i = 0; i < 16 / LPR; ++i) {
        const size_t row = baseRow + i * LPR;
        if (row >= rows) continue;
        float4 v = pv[i];
        v.x += b4.x; v.y += b4.y; v.z += b4.z; v.w += b4.w;
#pragma unroll
        for (int s = 0; s < SETS; ++s) {
          const YT* y = Y + ((s * RW + rw) * 16 + rl0 + i * LPR) * LDY + c4;
          if constexpr (A16) {
            const uint2 h = *reinterpret_cast<const uint2*>(y);
            const float2 lo = __half22float2(asH2(h.x)), hi = __half22float2(asH2(h.y));
            v.x += lo.x; v.y += lo.y; v.z += hi.x; v.w += hi.y;
          } else {
            const float4 f = *reinterpret_cast<const float4*>(y);
            v.x += f.x; v.y += f.y; v.z += f.z; v.w += f.w;
          }
        }
        pairSt4<PT>(x, row * C + c, v);
      }
    }
  }
}
template <int C, int WM, class PT>
__global__ void __launch_bounds__(WM * 64) fusedTransitionSplitK(float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ W1t, const half* __restrict__ W2, size_t rows, int I,
    const float* __restrict__ b1, const float* __restrict__ b2) {
  constexpr int NC = FTS_NC, WARPS = 2 * WM, NTH = 32 * WARPS, R = 16 * WM, LDX = C + 8, KS = C / 16, NTO = C / 16, LDH = NC + 8;
  constexpr size_t XS = (size_t)R * LDX * 2 > (size_t)2 * R * LDH * 2 ? (size_t)R * LDX * 2 : (size_t)2 * R * LDH * 2;
  constexpr size_t STAGE = (size_t)2 * C * NC * 2;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = (half*)smem;                                    // [R][LDX], then the intermediate [2][R][LDH]
  unsigned char* stages = smem + XS;
  auto W1s = [&](int s) { return (half*)(stages + s * STAGE); };
  auto W2s = [&](int s) { return W1s(s) + C * NC; };
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, wm = warp >> 1, wn = warp & 1;
  size_t row0 = (size_t)blockIdx.x * R;
  int chunks = I / NC;
  constexpr int IT1 = C * (NC / 8) / NTH, IT2 = NC * (C / 8) / NTH;
  static_assert(C * (NC / 8) % NTH == 0 && NC * (C / 8) % NTH == 0, "whole stage loads");
  auto issue = [&](int j, int st) {
    half *a = W1s(st), *w2 = W2s(st);
#pragma unroll
    for (int it = 0; it < IT1; ++it) {
      const int t = it * NTH + (int)threadIdx.x, k = t / (NC / 8), c = (t % (NC / 8)) * 8;
      cpAsync16(a + stageSw<NC>(k, c), W1t + ((size_t)j * C + k) * NC + c, true);
    }
#pragma unroll
    for (int it = 0; it < IT2; ++it) {
      const int t = it * NTH + (int)threadIdx.x, k = t / (C / 8), c = (t % (C / 8)) * 8;
      cpAsync16(w2 + w2Sw<C>(k, c), W2 + (size_t)(j * NC + k) * C + c, true);
    }
    cpCommit();
  };
  issue(0, 0);
  lnRowsToShared<C, R, WARPS, PT>(x, [&](int r) { size_t row = row0 + r; return row < rows ? row : SIZE_MAX; },
                                  lnScale, lnOffset, Xs, LDX, warp, lane);
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) ldsm4(xa[ks], Xs + (wm * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  float acc[NTO][4] = {};
  for (int j = 0; j < chunks; ++j) {
    int st = j & 1;
    // chunk j's weights have landed, every warp has its rows (j 0) and is done with chunk j - 1's stage and the
    // intermediate buffer the chunk after next writes
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const half *a = W1s(st), *w2 = W2s(st);
    half* Hs = Xs + st * R * LDH;
    float ha[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {           // this warp's 16 of the chunk's 32 columns
      uint32_t fa[4];
      ldsm4t(fa, a + stageSw<NC>(ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), wn * 16 + (lane >> 4) * 8));
      mma16816(ha[0], xa[ks], fa[0], fa[1]); mma16816(ha[1], xa[ks], fa[2], fa[3]);
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int c = wn * 16 + nt * 8 + tig * 2;
      float bb0 = b1[j * NC + c], bb1 = b1[j * NC + c + 1];
      *reinterpret_cast<half2*>(Hs + (wm * 16 + g) * LDH + c) = __floats2half2_rn(fmaxf(ha[nt][0] + bb0, 0.f), fmaxf(ha[nt][1] + bb1, 0.f));
      *reinterpret_cast<half2*>(Hs + (wm * 16 + g + 8) * LDH + c) = __floats2half2_rn(fmaxf(ha[nt][2] + bb0, 0.f), fmaxf(ha[nt][3] + bb1, 0.f));
    }
    asm volatile("bar.sync %0, 64;" ::"r"(1 + wm) : "memory");     // the pair's two halves
#pragma unroll
    for (int t = 0; t < NC / 16; ++t) {
      uint32_t pa[4];
      ldsm4(pa, Hs + (wm * 16 + (lane & 15)) * LDH + t * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int et = 0; et < NTO; et += 2) {
        uint32_t vb[4];
        ldsm4t(vb, w2 + w2Sw<C>(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), wn * (C / 2) + (et + (lane >> 4)) * 8));
        mma16816(acc[et], pa, vb[0], vb[1]); mma16816(acc[et + 1], pa, vb[2], vb[3]);
      }
    }
  }
  // the residual, 64 columns a pass through the shared memory (free once every warp is past its last chunk)
  __syncthreads();
  constexpr int LDY = 64 + 4;
  float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * LDY;
  static_assert((size_t)WARPS * 16 * LDY * 4 <= XS + 2 * STAGE, "the staging fits");
#pragma unroll
  for (int q = 0; q < C / 128; ++q) {
#pragma unroll
    for (int e8 = 0; e8 < 8; ++e8) {
      int c = e8 * 8 + tig * 2;
      *reinterpret_cast<float2*>(Ys + g * LDY + c) = make_float2(acc[q * 8 + e8][0], acc[q * 8 + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * LDY + c) = make_float2(acc[q * 8 + e8][2], acc[q * 8 + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      int rl = i * 2 + (lane >> 4), cl = (lane & 15) * 4, c = wn * (C / 2) + q * 64 + cl;
      size_t row = row0 + wm * 16 + rl;
      if (row >= rows) continue;
      float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * LDY + cl);
      float4 v = pairLd4<PT>(x, row * C + c);
      v.x += a4.x + b2[c]; v.y += a4.y + b2[c + 1]; v.z += a4.z + b2[c + 2]; v.w += a4.w + b2[c + 3];
      pairSt4<PT>(x, row * C + c, v);
    }
    __syncwarp();
  }
}
