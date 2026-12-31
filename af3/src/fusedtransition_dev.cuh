// fusedtransition_dev.cuh - fusedtransition's types, device helpers and the declarations of the kernels compiled apart (fusedtransition_kernels.cuh). No host state, no __device__ variable.
#pragma once
#include "kern_dev.cuh"
#include "fusedtriangle_dev.cuh"
// The pair transition in one kernel on the f16 path: x += SwiGLU(LN(x) W1) W2, with the 4C-wide
// intermediate never leaving the chip. The unfused form writes and reads it (2 KB a pair at C 128,
// most of the transition's HBM traffic): LN -> GEMM -> SwiGLU -> GEMM is four passes over bytes
// this keeps in registers.
//
// A block is 64 rows on 4 warps, a warp 16 rows: its LayerNorm'd rows stay in registers as MMA A
// fragments for the whole kernel; the intermediate is walked in chunks of 32 columns (and their 32
// SwiGLU partners), each chunk's a and b computed on the tensor cores, gated in f32, packed
// straight into A fragments of the second GEMM (the flash kernel's P trick), and accumulated into
// the 16 x C output. The weights stream through shared memory, double-buffered.

constexpr int FT_NC = 32;

template <int C, int NC = FT_NC, bool RELU = false>
__host__ __device__ constexpr size_t ftStage() {   // W1 a (and b) chunks [C][NC] (stageSw), W2 chunk [NC][C] (w2Sw)
  return (size_t)(RELU ? 1 : 2) * C * NC * 2 + (size_t)NC * C * 2;
}
// a W2 stage row is C halves unpadded (128 or 256: 16 or 32 16-byte chunks), the chunk index XOR-swizzled by
// the row's low three bits: ldmatrix.trans reads eight consecutive rows at one chunk
template <int C>
__device__ __forceinline__ int w2Sw(int k, int c) {
  static_assert(C == 64 || C == 128 || C == 256, "8, 16 or 32 chunks a row");
  return k * C + (c ^ ((k & 7) << 3));
}
template <int C, int WARPS, bool RELU = false, int MT = 1, int NC = FT_NC, class PT = float, int NST = 2,
          int MINB = ((C == 128 || C == 64) && WARPS == 4 && MT == 1 && NC == 16 && NST == 2) ? (LF_ACC16 && RELU && C == 128 ? 4 : 3) : 1>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, (C == 64 && WARPS == 4 && MT == 1 && NC == 16) ? 3 : 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
fusedTransitionK(float* __restrict__ x, const float* __restrict__ lnScale,
    const float* __restrict__ lnOffset, const half* __restrict__ W1t, const half* __restrict__ W2, size_t rows, int I,
    const float* __restrict__ b1 = nullptr, const float* __restrict__ b2 = nullptr)
;

// AF2's pair transition (ReLU, C 128, 16-column chunks of the intermediate) for a SMALL pair, in warp sets (triInSK's
// reason, fused256.cuh): a block is RW row tiles of 16 and SETS sets of RW warps - the rows LayerNorm'd once by all of
// them, then set k takes chunks k, k + SETS, ... of the I-wide intermediate through stages of its own, into f16
// accumulators of its own; the sets' sums are added in f32 with the bias and the residual (so not the one-set kernel's
// bits: each set's f16 running sum is a quarter or half as long).
// (the sets' sums handed over in the accumulators' own type: f16 for AF2's f16 accumulators, f32 for AF3's - rounded to
// f16 there they took an extra rounding the one-set kernel never made, and an overflow past 65504)
template <int C, int RW, int SETS, bool RELU = true> __host__ __device__ constexpr size_t ftSTail() {
  return (size_t)RW * SETS * 16 * (C / 2 + 4) * (LF_ACC16 && RELU ? 2 : 4);
}
template <int C, int RW, int SETS, bool RELU = true> constexpr size_t ftSSmem() {
  const size_t rows = (size_t)16 * RW * (C + 8) * 2, tail = ftSTail<C, RW, SETS, RELU>();
  return rows + (size_t)SETS * 2 * ftStage<C, 16, RELU>() + (tail <= rows ? 0 : tail);
}
template <int C, int RW, int SETS, class PT, bool RELU = true>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
fusedTransitionSK(float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
 const half* __restrict__ W1t, const half* __restrict__ W2, size_t rows, int I,
 const float* __restrict__ b1, const float* __restrict__ b2);

// AlphaFold 2's transition at C 256 (its MSA, bf16 rows - the MSA16 stack's) in one kernel. fusedTransitionK holds a
// warp's whole 16 x C output, which at C 256 is 128 accumulators a lane beside the 64 of its LayerNorm'd rows (255
// registers). Here a PAIR of warps shares 16 rows and splits the output's columns: each computes half of a 32-column
// chunk of the intermediate (ReLU'd, into shared memory), the pair meets at a named barrier, and each takes the whole
// chunk against its half of W2 - 64 accumulators a lane. WM row tiles (2 * WM warps). The LayerNorm'd rows go to
// registers once; their shared memory then holds the chunk's intermediate, and all of it the residual's staging.
// On an RTX PRO 6000 (sm_120) at WM 4, 1,000 residues x 508 rows: 2.41 -> 2.00 ms a call against the LayerNorm and two
// cuBLASLt GEMMs it replaces; on an A100 3.78 against 3.57, so it is sm_12x's (af2 evoformer.cuh)
constexpr int FTS_NC = 32;
template <int C, int WM>
__host__ __device__ constexpr size_t ftSplitSmem() {
  constexpr size_t xs = (size_t)16 * WM * (C + 8) * 2, hs = (size_t)2 * 16 * WM * (FTS_NC + 8) * 2;
  return (xs > hs ? xs : hs) + 2 * (size_t)2 * C * FTS_NC * 2;
}
template <int C, int WM, class PT>
__global__ void __launch_bounds__(WM * 64) fusedTransitionSplitK(float* __restrict__ x, const float* __restrict__ lnScale,
 const float* __restrict__ lnOffset, const half* __restrict__ W1t, const half* __restrict__ W2, size_t rows, int I,
 const float* __restrict__ b1, const float* __restrict__ b2);
#ifndef FT_SWIGLU_SETS
#define FT_SWIGLU_SETS 2
#endif
#ifndef FT_ONE_STAGE
#define FT_ONE_STAGE 1
#endif
