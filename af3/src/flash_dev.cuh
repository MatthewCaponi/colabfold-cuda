// flash_dev.cuh - flash's types and device helpers, for every file that compiles kernels. No kernel, no host state.
#pragma once
#include "kern_dev.cuh"
// Turing (sm_75, a T4) has no m16n8k16 and no cp.async: there the MMA is two m16n8k8 over the same
// fragments (a0 a1 / b0 the first eight k, a2 a3 / b1 the second - the accumulation order the k16
// instruction uses), and a copy is a 16-byte load and shared store (the kernels' barriers already
// order it: commit and wait become nothing)
// Volta (sm_70, a V100) has neither m16n8k8 nor ldmatrix: the m16n8k8 below is computed from the operand fragments by
// warp shuffles (each thread gathers its two rows of A from its own quad and its two columns of B from the quads that
// hold them, f32 sums) - the same fragments and results as the instruction, without the tensor cores. Not inlined:
// a call each, where inlined into the unrolled kernels the device code grew ~50x and cicc ran past 35 minutes
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
__device__ __noinline__ void mma1688Emu(float* acc, uint32_t a0, uint32_t a1, uint32_t b) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    uint32_t ar0 = __shfl_sync(~0u, a0, g * 4 + s), ar1 = __shfl_sync(~0u, a1, g * 4 + s);
    uint32_t bc0 = __shfl_sync(~0u, b, (2 * t) * 4 + s), bc1 = __shfl_sync(~0u, b, (2 * t + 1) * 4 + s);
    float2 x0 = __half22float2(*reinterpret_cast<__half2*>(&ar0)), x1 = __half22float2(*reinterpret_cast<__half2*>(&ar1));
    float2 y0 = __half22float2(*reinterpret_cast<__half2*>(&bc0)), y1 = __half22float2(*reinterpret_cast<__half2*>(&bc1));
    acc[0] = fmaf(x0.x, y0.x, fmaf(x0.y, y0.y, acc[0])); acc[1] = fmaf(x0.x, y1.x, fmaf(x0.y, y1.y, acc[1]));
    acc[2] = fmaf(x1.x, y0.x, fmaf(x1.y, y0.y, acc[2])); acc[3] = fmaf(x1.x, y1.x, fmaf(x1.y, y1.y, acc[3]));
  }
}
__device__ __noinline__ void mma1688hEmu(uint32_t* d, uint32_t a0, uint32_t a1, uint32_t b) {
  float2 r0 = __half22float2(*reinterpret_cast<__half2*>(&d[0])), r1 = __half22float2(*reinterpret_cast<__half2*>(&d[1]));
  float acc[4] = {r0.x, r0.y, r1.x, r1.y};
  mma1688Emu(acc, a0, a1, b);
  __half2 h0 = __floats2half2_rn(acc[0], acc[1]), h1 = __floats2half2_rn(acc[2], acc[3]);
  d[0] = *reinterpret_cast<uint32_t*>(&h0); d[1] = *reinterpret_cast<uint32_t*>(&h1);
}
#endif
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ < 750
  mma1688Emu(d, a[0], a[1], b0); mma1688Emu(d, a[2], a[3], b1);
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
// row sums only (column 0 of m16n8k16): columns 1..7 are identical when B is all ones, so d1 and d3 need not live across tiles
__device__ __forceinline__ void mma16816_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  float d1, d3;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};"
               : "+f"(d0), "=f"(d1), "+f"(d2), "=f"(d3)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  float d[4] = {d0, 0.f, d2, 0.f};
  mma16816(d, a, b0, b1);
  d0 = d[0]; d2 = d[2];
#endif
}
// the same with an f16 accumulator (two half2 registers: row g, row g + 8) - flashGrid2R's scores
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ < 750
  mma1688hEmu(d, a[0], a[1], b0); mma1688hEmu(d, a[2], a[3], b1);
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
// m16n8k8 with an f16 accumulator (an 8-wide head's Q K^T)
__device__ __forceinline__ void mma1688h(uint32_t* d, uint32_t a0, uint32_t a1, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  mma1688hEmu(d, a0, a1, b);
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(a1), "r"(b));
#endif
}
// every one of these carries a "memory" clobber: without it the compiler takes cp.async, the group wait and
// ldmatrix for instructions that touch no memory and may schedule an ldmatrix ahead of the wait or the
// barrier that makes the tile it reads complete - a race that a neighbouring plain shared load had been
// pinning in place (found when a form of the grid kernel without its bias loads came out nondeterministic)
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
// sm_75 has no cp.async: cpAsync16 there is a load and a store, so a kernel "prefetching" its next stage
// blocks on it right where it meant to overlap. A kernel that cares loads the next stage into registers
// before its compute (RegStage::load) and stores it into the idle stage after (store) - LF_REG_STAGES
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define LF_REG_STAGES 1
#else
#define LF_REG_STAGES 0
#endif
// LF_SM_SMEM: the shared memory one SM holds on the architecture this pass compiles for (CUDA's table of compute
// capabilities); 0 in the host pass, which does not read __launch_bounds__
#if !defined(__CUDA_ARCH__)
#define LF_SM_SMEM 0
#elif __CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 870
#define LF_SM_SMEM (164 << 10)
#elif __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 1030
#define LF_SM_SMEM (228 << 10)
#elif __CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 720
#define LF_SM_SMEM (96 << 10)
#elif __CUDA_ARCH__ == 750
#define LF_SM_SMEM (64 << 10)
#else                                                    // 86, 89, 120, 121
#define LF_SM_SMEM (100 << 10)
#endif
// a __launch_bounds__ minimum of `want` blocks an SM, no more than shared memory seats at `smem` bytes a block (and the
// 1 KB the driver reserves a block). A minimum the SM cannot seat buys no occupancy and still caps the registers at
// 64 K / (want x threads): on the RTX PRO 6000's 100 KB, triIn256K's four at 34.8 KB a block (two seat) held it to 128
// registers with 8-24 bytes spilled - 1,145 us a launch at 988 tokens against 1,105 without.
constexpr int fitBlocks(int want, size_t smem) {
  const int seated = LF_SM_SMEM ? (int)((size_t)LF_SM_SMEM / (smem + 1024)) : want;
  return seated < 1 ? 1 : seated < want ? seated : want;
}
template <int N> struct RegStage {
  uint4 v[N];
  __device__ __forceinline__ void load(int i, const void* src) { v[i] = *reinterpret_cast<const uint4*>(src); }
  __device__ __forceinline__ void store(int i, void* dst) const { *reinterpret_cast<uint4*>(dst) = v[i]; }
};
__device__ __forceinline__ void cpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void cpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
__device__ __noinline__ void ldsm2Emu(uint32_t* r, uint32_t a) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 0; m < 2; ++m) {
    uint32_t row = __shfl_sync(~0u, a, 8 * m + (lane >> 2)) + (lane & 3) * 4;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r[m]) : "r"(row) : "memory");
  }
}
__device__ __noinline__ void ldsm4Emu(uint32_t* r, uint32_t a) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    uint32_t row = __shfl_sync(~0u, a, 8 * m + (lane >> 2)) + (lane & 3) * 4;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(r[m]) : "r"(row) : "memory");
  }
}
__device__ __noinline__ void ldsm4tEmu(uint32_t* r, uint32_t a) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    uint32_t r0 = __shfl_sync(~0u, a, 8 * m + 2 * (lane & 3)) + (lane >> 2) * 2;
    uint32_t r1 = __shfl_sync(~0u, a, 8 * m + 2 * (lane & 3) + 1) + (lane >> 2) * 2;
    unsigned short lo, hi;
    asm volatile("ld.shared.b16 %0, [%1];" : "=h"(lo) : "r"(r0) : "memory");
    asm volatile("ld.shared.b16 %0, [%1];" : "=h"(hi) : "r"(r1) : "memory");
    r[m] = (uint32_t)lo | ((uint32_t)hi << 16);
  }
}
#endif
// (Volta: the rows' addresses shuffled from the lanes that name them, then 32-bit shared loads - or, transposed, two
// 16-bit loads from consecutive rows - giving each thread the registers ldmatrix gives it)
__device__ __forceinline__ void ldsm2(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  ldsm2Emu(r, a);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1]) : "r"(a) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  ldsm4Emu(r, a);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
  ldsm4tEmu(r, a);
#else
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#endif
}

constexpr int FA_BK = 64;
template <int D> __host__ __device__ constexpr int fa2Ldk() { return D == 32 || D == 8 ? D : D + 8; }
template <int D> __device__ __forceinline__ int fa2Kv(int r, int c) {
  if constexpr (D == 32) return r * D + (c ^ (((r >> 1) & 3) << 3));
  else if constexpr (D == 8) return r * 8 + c;
  else return r * (D + 8) + c;
}
template <int D, int WARPS, int BK = FA_BK> __host__ __device__ constexpr size_t faStage() {
  return (size_t)2 * BK * fa2Ldk<D>() * 2 + (size_t)(16 * WARPS) * (BK + 8) * 2 + BK * 4;
}

constexpr uint32_t ONES_H2 = 0x3C003C00u;      // half2(1, 1)

// The same attention for few blocks (a token transformer: one row, 16 heads, a few hundred
// tokens - 80 blocks of 64 queries on 108 SMs). A block is 16 queries and KS warps, each warp
// streaming every KS-th key tile through its own double buffer, merged at the end
// (flash-decoding's split over keys, inside a block).
constexpr int FS_BK = 32;
template <int D> __host__ __device__ constexpr size_t fsStage() {
  return (size_t)2 * FS_BK * (D + 8) * 2 + (size_t)16 * (FS_BK + 8) * 2 + FS_BK * 4;
}

// TWO query tiles a warp (32 rows, BQ = 32 x WARPS), f16 scores, unmasked, dense rows, cp.async double-buffered:
// every K and V fragment a warp loads from shared memory feeds both tiles' MMAs. With heads 32 wide the one-tile
// kernel reads ~10 bytes of shared memory a score (K and V 8, the bias 2) against 64 multiply-adds - bound by
// that bandwidth (~240 cycles a block-tile for ~54 of tensor work); this halves the K/V part.
// RR: grid rows a block (WARPS warps each, the same head and queries): the bias tile, the same for every
// row, is read from L2 once for all RR of them - at RR 1 it is two thirds of the block's L2 traffic
// K and V rows: at D 32 unpadded 64-byte rows, each 16-byte chunk XOR-swizzled by (row >> 1) & 3, so the
// cp.async writes (two rows a 128-byte line) and the 8-row ldmatrix reads both hit distinct banks - the
// padded 80-byte rows were conflict-free to read and conflicting to write: --bench-grid 5.65 -> 5.24 ms at
// 1,044 tokens, 0.204 -> 0.191 at 300, bit-identical. Otherwise D + 8 as before. (The same swizzle on the
// bias tile - 128-byte rows, chunk ^ row & 7 - was measured 3.6% slower: wider rows, more address math.)
// At D 8 (AF2's extra stack) a row is one 16-byte chunk, unpadded: eight rows are 128 contiguous bytes, conflict-free
// LF_ACC16 (AF2's binary defines it): flashGrid2R's 32-wide forms accumulate P V in f16 - 16 fewer registers a thread,
// four blocks an SM where f32 accumulation held three - with P taken against the running maximum plus 8 (so P <= 1
// under the speculative softmax's stale maximum too, and the f16 sum stays in range); o / l is unchanged by the shift.
// gridOutK's and fusedTransitionK's output accumulators likewise (fusedtriangle.cuh, fusedtransition.cuh). Not AF3's:
// its grid attention walks thousands of keys, and an f16 accumulator's rounding grows with them
#ifndef LF_ACC16
#define LF_ACC16 0
#endif
template <int D, int WARPS, int BK, int MT = 2, int RR = 1> __host__ __device__ constexpr size_t fa2Stage() {
  return (size_t)RR * 2 * BK * fa2Ldk<D>() * 2 + (size_t)(16 * MT * WARPS) * (BK + 8) * 2;
}
#ifndef FA2_HEAD_FAST
#define FA2_HEAD_FAST LF_ACC16
#endif
// FP8 (e4m3) grid attention where the card has FP8 tensor instructions (fp8Tensor): the unmasked, dense 32-wide form
// flashGrid2R takes, its Q K^T and P V in m16n8k32 e4m3 MMAs (half the f16 form's MMAs). Q is rounded to e4m3 as it is
// loaded (scale, log2(e) and a query bias folded in first), K and V by the projection (gridInK's kv8) into K8 and V8
// [row][pos][W], V then by fp8VtK into Vt8 [row][W][NK] - transposed, since there is no 8-bit ldmatrix.trans, each 32-key
// group permuted (logical position p, r = p mod 16, t = r / 4, b = r mod 4, holds physical key 16 * (p / 16) + (b < 2 ?
// 2t + b : 6 + 2t + b)) so a thread's P accumulators are already an m16n8k32 A fragment, the keys padded to 64 with zeros. P = 2^(s - m + 8), in
// [0, 256] (e4m3's range used), rounded to e4m3; l summed from the rounded P by an MMA against ones, so it normalises
// what P V summed. Emulated on the A100 first (q, k, v and P rounded through e4m3: 5CAJ 0.016 A from the f16 fold);
// On Colab's RTX PRO 6000 (--bench-grid, 256 rows): 249 / 301 TFLOP/s at 1,000 / 4,000 tokens against flashGrid2R's
// 207 / 230, output relRMS 3.5e-2 from the f32-score reference (2R's 3.2e-4). In the fold the attention is 262 -> 208 ms
// of a 988-token trunk (+18 of fp8VtK) and 6.43 -> 4.88 s at 2,964 (+0.17): the trunk 750 -> 707 ms and 11.18 -> 9.82
// s; 5CAJ self-templated 0.171 -> 0.170 A, 1BRS 0.485 both, 1TIM 1.007 -> 1.006 (chunked, under the since-removed --big, the same),
// a single-sequence 68-mer 0.054 A from the f16 fold. 🔴 Its block asks for two an SM (__launch_bounds__ ..., 2): Q
// rounded to e4m3 in the kernel took it to 97 registers, ONE 12-warp block an SM, and 30% slower than the same kernel
// reading a pre-rounded Q at 80. (CUDA 12.8 on: the f16-accumulating e4m3 MMA)
#ifndef LF_FP8_ATTN
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define LF_FP8_ATTN 1
#else
#define LF_FP8_ATTN 0
#endif
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && LF_FP8_ATTN
#define LF_FP8_DEVICE 1
#else
#define LF_FP8_DEVICE 0
#endif
#if LF_FP8_DEVICE
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) {    // two f16 -> two e4m3 in the low 16 bits (lo, hi)
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
#endif
