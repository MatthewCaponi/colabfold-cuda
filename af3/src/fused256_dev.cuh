// fused256_dev.cuh - fused256's types, device helpers and the declarations of the kernels compiled apart (fused256_kernels.cuh). No host state, no __device__ variable.
#pragma once
#include "kern_dev.cuh"
#include "fusedtriangle_dev.cuh"
#ifndef TOUT90_R
#define TOUT90_R 2
#define TOUT90_NST 2
#endif
template <int C, int WARPS, int NC = 32, int XROUNDS = 1, class PT = float, class TG = half,
          int MINB = (C <= 256 && WARPS == 8 && XROUNDS == 1) ? 2 : 1>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
transitionUpK(const float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ W1t, TG* __restrict__ gated, size_t rows, int I)
;

// transitionUpK for a small pair, in warp sets (triInSK's reason): a block is RW row tiles of 16 and SETS sets of RW
// warps - the rows LayerNorm'd once by all of them, then set k takes the intermediate's 16-column chunks k, k + SETS, ...
// through stages of its own and writes their gated columns itself. W1t: tileTransitionUp's 32-column tiles.
template <int C, int RW, int SETS> __host__ __device__ constexpr size_t transitionUpSSmem() {
  const size_t stage = (size_t)2 * C * 16 * 2, rows = (size_t)16 * RW * (C + 8) * 2;
  return SETS * stage + (rows > SETS * stage ? rows : SETS * stage);
}
template <int C, int RW, int SETS, class PT, class TG>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
transitionUpSK(const float* __restrict__ x, const float* __restrict__ lnScale,
 const float* __restrict__ lnOffset, const half* __restrict__ W1t, TG* __restrict__ gated, size_t rows, int I);
// transitionUpK's dynamic shared memory: the larger of the LN'd rows and the two weight stages
// (in rounds, Xs shares stage 1 at smem + STAGE while stage 0 is in flight during the prologue)
template <int C, int WARPS, int NC = 32, int XROUNDS = 1>
constexpr size_t transitionUpSmem() {
  constexpr size_t stage = (size_t)2 * C * NC * 2, rows = (size_t)16 * WARPS / XROUNDS * (C + 8) * 2;
  if constexpr (XROUNDS > 1) return stage + (rows > stage ? rows : stage);
  else return rows > 2 * stage ? rows : 2 * stage;
}

// ---------------------------------------------------------------- the triangle's output side
// RectMap: the kernels' rows as a RECTANGLE of the padded pair space (triangleBlocked's blocks) - rows [i0, i0 + size / J),
// columns [j0, j0 + J), q = (i - i0) J + (j - j0) a row's own index, and every operand and output plane `size` long; J 0:
// the whole padded plane, as before
// T (the input kernel): its rows read the pair TRANSPOSED - row (u, v) takes pair (v, u) - so the
// incoming triangle's operands come out with the contraction's index contiguous, as the outgoing one's do (an FP8 GEMM
// takes only that layout); its t2 rows still land at their own pair's place, where the output kernel reads them
// ab0, ab1: the input kernel's a/b steps [ab0, ab1) alone (triIn256K; -1 all of them)
// stride: the output kernel's product planes' length where it is not `size` (a chunk of a rectangle's rows, its product
// handed from the chunk's first row: sharded.cuh's gate made a chunk at a time)
struct RectMap { int i0 = 0, J = 0, j0 = 0; size_t size = 0; bool T = false; int ab0 = 0, ab1 = -1; size_t stride = 0; };
// prod: channel-major [C][Lp][Lp] f32 (the padded contraction's output); t2: the gating linear's raw
// output, [Lp * Lp][C] f16 (triInK's); pair: [L * L][C] f32. A block is 16 WARPS pairs: the product
// tile is staged channel-major (stride R + 1: the per-row reductions read a column, conflict-free), the
// centre norm's statistics taken per row, and each warp's A fragments built straight from the tile,
// normalised on the way; the tile's memory then holds Wout's stages, 32 output columns at a time.
// TT, NC: the tile's type and the output columns a weight stage holds. A float tile at 32 columns is 66.5 KB a
// block (two an SM on an A100); a bf16 tile at 16 is 34 KB (four, the registers' limit) - the product held
// at AF3's activation precision, which is what AF3's own triangle runs in
template <int C, int WARPS, class TT = float, int NC = 32, class TP = float>
__host__ __device__ constexpr size_t triangleOutSmem() {
  constexpr int R = 16 * WARPS;
  constexpr bool VEC = sizeof(TT) == 2 && sizeof(TP) == 2;      // (triangleOutK's 16-byte product loads)
  constexpr size_t tile = (size_t)C * (R + (VEC ? 8 : 0)) * sizeof(TT), stages = (size_t)2 * C * NC * 2 + (size_t)R * (NC + 4) * 4;
  return (tile > stages ? tile : stages) + (VEC ? 2 * (size_t)R * 4 + 2 * (size_t)C * 4 : 0);
}
// The triangle's output gate t2 in memory: f16, or e4m3 (T2 = __nv_fp8_e4m3: ESMFold2's FP8 triangle, half the bytes
// of the [rows, C] gate written by the input kernel and read by the output one). Four channels load as a G4.
template <class T2> using G4 = std::conditional_t<sizeof(T2) == 1, uint32_t, uint2>;
template <class T2> __device__ __forceinline__ void t2St2(T2* p, float x, float y) {
  if constexpr (sizeof(T2) == 1) *reinterpret_cast<__nv_fp8x2_e4m3*>(p) = __nv_fp8x2_e4m3(make_float2(x, y));
  else *reinterpret_cast<half2*>(p) = __floats2half2_rn(x, y);
}
template <class T2> __device__ __forceinline__ void t2Dec4(G4<T2> w, float2& g01, float2& g23) {
  if constexpr (sizeof(T2) == 1) {
    __nv_fp8x2_e4m3 lo, hi; lo.__x = (__nv_fp8x2_storage_t)(w & 0xffffu); hi.__x = (__nv_fp8x2_storage_t)(w >> 16);
    g01 = float2(lo); g23 = float2(hi);
  } else {
    g01 = __half22float2(*reinterpret_cast<half2*>(&w.x)); g23 = __half22float2(*reinterpret_cast<half2*>(&w.y));
  }
}
#ifndef OPUS_C64_MINB_IN
#define OPUS_C64_MINB_IN 6
#endif
#ifndef OPUS_C64_MINB_OUT
#define OPUS_C64_MINB_OUT 8
#endif
template <int C, int WARPS, class TT = float, int NC = 32, class TP = float, bool BIAS = false, class PT = float,
          int MINB = (C == 64 && WARPS == 4 && NC == 16 && !BIAS) ? OPUS_C64_MINB_OUT : (C <= 128 && WARPS == 4 && NC == 16) ? 4 : (C == 256 && WARPS == 4 && NC == 16) ? 3 : (C <= 128 && WARPS == 4) ? 2 : 1,
          class T2 = half>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, (C <= 128 && WARPS == 4) ? 2 : 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
triangleOutK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
    const float* __restrict__ cnOffset, const half* __restrict__ Woutt, const T2* __restrict__ t2,
    float* __restrict__ pair, int L, int Lp, const float* __restrict__ ob = nullptr, RectMap rm = {})
;

// ---------------------------------------------------------------- the triangle's input side
// af3's triInK, re-laid for 256 channels: at its 32-column steps the weight stages (82 KB) sit
// beside the LN'd rows (68 KB), one block an SM. Here the steps are 16 columns and the stages take the
// rows' memory once they are A fragments, so a block is the rows' 68 KB and two fit an SM.
// Output as triInK's: a, b channel-major padded planes (interleaved split, masked), t2 the gating
// linear's raw output over the padded rows.
// TA: a and b's type - f16, or bf16 so the contraction can write a bf16 product (an f16 one overflows)

// its dynamic shared memory: the LN'd rows, or the two weight stages and the a/b/t2 staging after them;
// in ROUNDS (xrounds > 1), one round's 16 * warps / xrounds rows share smem + 2 * STAGE with Ta/Tb/Ys
// (Xs is consumed during the prologue's round loop before the main step loop ever writes Ta/Tb/Ys),
// keeping triIn256Smem(256, 16, 8) at 49,664 B (<= 64 KB on T4 sm_75, and 2 blocks/SM in 100 KB on sm_89/sm_120)
template <class TA = half> constexpr size_t triIn256Smem(int C, int warps, int xrounds = 1, int mt = 1) {
  size_t stage = (size_t)2 * C * 16 * 2;
  size_t rows = (size_t)16 * (warps * mt / xrounds) * (C + 8) * 2;
  size_t ab = (size_t)2 * 8 * (16 * warps * mt + 8) * sizeof(TA), t2s = (size_t)warps * 16 * 32 * 2;
  size_t tail = ab > t2s ? ab : t2s;
  if (mt > 1 && xrounds == mt) {
    size_t pro = stage + rows, main = 2 * stage + tail;
    return pro > main ? pro : main;
  }
  size_t stages = 2 * stage + (xrounds > 1 && rows > tail ? rows : tail);
  return xrounds == 1 && rows > stages ? rows : stages;
}
template <int C, int WARPS, class TA = half, int XROUNDS = 1, bool BIAS = false, class PT = float, int MT = 1,
          int MINB = ((C == 128 && WARPS == 4 && MT == 2) || (C == 256 && WARPS == 4 && XROUNDS == 1 && MT == 1)) ? 4
                   : (C == 256 && WARPS == 8 && XROUNDS == 1 && MT == 1) ? 2 : 1,
          class T2 = half>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, fitBlocks((C == 128 && WARPS == 4 && MT == 2) ? 2 : 1, triIn256Smem<TA>(C, WARPS, XROUNDS, MT)))
#else
__global__ void __launch_bounds__(WARPS * 32, fitBlocks((C == 64 && WARPS == 4 && MT == 2 && XROUNDS == 1 && !BIAS) ? OPUS_C64_MINB_IN : MINB, triIn256Smem<TA>(C, WARPS, XROUNDS, MT)))
#endif
triIn256K(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const half* __restrict__ Wt,
    TA* __restrict__ a, TA* __restrict__ b, T2* __restrict__ t2, int n, int np, size_t cs,
    const float* __restrict__ bias = nullptr, RectMap rm = {})
;

// The triangle's input kernel for a SMALL pair, where the card is idle and a call is one block's latency (68 residues:
// 81 blocks on 108 SMs, each warp stalled three cycles in four on its own chain of MMAs): a block is RW row tiles of
// 16 and SETS sets of RW warps - the rows LayerNorm'd once by all of them (16 / SETS rows a warp), then set k takes the
// weight's steps k, k + SETS, ... through stages of its own, so a warp's chain is 20 / SETS steps where it was 20.
// triIn256K's weight tiles, outputs and arithmetic (C 128, the whole plane; bias: AF2's, or none).
// its shared memory: each set's first stage, then a region that is the rows until they are fragments and after that
// each set's second stage and the a/b and t2 staging
template <int C, int RW, int SETS, class TA> __host__ __device__ constexpr size_t triInSTail() {
  return (size_t)SETS * 2 * 8 * (16 * RW + 8) * sizeof(TA) + (size_t)RW * SETS * 16 * 32 * 2;
}
template <int C, int RW, int SETS, class TA> __host__ __device__ constexpr size_t triInSSmem() {
  const size_t rows = (size_t)16 * RW * (C + 8) * 2, stage = (size_t)2 * C * 16 * 2, late = SETS * stage + triInSTail<C, RW, SETS, TA>();
  return SETS * stage + (rows > late ? rows : late);
}
template <int C, int RW, int SETS, class TA, class PT, bool BIAS = false>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
triInSK(const float* __restrict__ pair, const float* __restrict__ mask,
 const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const half* __restrict__ Wt,
 TA* __restrict__ a, TA* __restrict__ b, half* __restrict__ t2, int n, int np, size_t cs,
 const float* __restrict__ bias);

// The triangle's output kernel for a small pair at ANY width, the weight streamed: triOutSK holds Wout whole (35 KB at
// 128 channels; 135 KB at 256, ESMFold2's). A block is RW row tiles of 16 and SETS sets of RW warps: the product tile
// centre-normed once by all of them into A fragments, then set k streams Wout's 16-column tiles k, k + SETS, ... through
// stages of its own and finishes each tile's columns (gate, residual) itself. Unbiased; a 16-bit product, the padded plane.
template <int C, int RW, int SETS, class TP> __host__ __device__ constexpr size_t triOutWSmem() {
  const size_t stage = (size_t)C * 16 * 2, early = (size_t)C * (16 * RW + 16 / sizeof(TP)) * sizeof(TP) + (size_t)16 * RW * (C + 8) * 2 + (size_t)2 * C * 4,
               late = SETS * stage + (size_t)RW * SETS * 16 * 20 * 4;
  return SETS * stage + (early > late ? early : late);
}
template <int C, int RW, int SETS, class TP, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1) triOutWK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
 const float* __restrict__ cnOffset, const half* __restrict__ Woutt, const half* __restrict__ t2,
 float* __restrict__ pair, int n, int np, size_t cs);
