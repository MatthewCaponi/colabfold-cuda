// trans90_dev.cuh - trans90's types and device helpers, for every file that compiles kernels. No kernel, no host state.
// trans90.cuh - the pair transition on Hopper (sm_90a), AF3's form at 128 channels for a bf16 pair:
//   x += W2 (silu(LN(x) W1a) * (LN(x) W1b)), hidden 512
// in one kernel, in place of fusedTransitionK (fusedtransition.cuh): persistent blocks of three warpgroups - one streaming the weight
// slices by TMA through a ring, two of 64 rows each. A 128-row tile is LayerNormed into a shared f16 tile (the K-major A operand; the
// raw rows kept beside it for the residual); per 64-wide slice of the hidden layer the two up-projections are wgmma products with
// both operands in shared memory, silu * gate is formed in registers - which ARE the next product's A fragments - and the down
// projection accumulates over the slices in registers (m64n128k16): the [rows, 512] hidden activation never leaves the multiprocessor.
// The form is ESMFold2's transIn90K (ef2/src/pair90.cuh, 256 channels and 1,024 hidden) at this model's widths.
// On a GH200 against fusedTransitionK (test_trans90, ms a call): 261^2 rows 0.075 / 0.108, 512^2 0.211 / 0.361, 1,024^2 0.780 / 1.370,
// the update's relRMS from a float64 reference the same 2.1e-2 (the bf16 pair's rounding). The staged rows' 16-byte pieces are swizzled
// by the row: laid 256 B apart unswizzled, a quad's eight rows shared a bank and the residual cost 0.025 ms of the 512^2 call.
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <utility>
#include "zstream.cuh"   // (#875: the pair stream's storage format)

namespace tr90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TR90 1
#else
#define LF_TR90 0
#endif
constexpr int C = 128, I = 512, BM = 128, BH = 64, NHC = I / BH, KS = C / 16;
constexpr int SLOT = 16384, NSLOT = 5, NTHR = 384;
constexpr int X_B = BM * C * 2;                               // the f16 tile, two slabs of [128 rows][64 channels]: 32 KB; the raw tile the same
constexpr int SMEM = 2 * X_B + NSLOT * SLOT + 2 * C * 4 + 2 * NSLOT * 8 + 1024;
constexpr int SMEM_F32 = X_B + BM * C * 4 + NSLOT * SLOT + 2 * C * 4 + 2 * NSLOT * 8 + 1024;
static_assert(SMEM <= 232448 && SMEM_F32 <= 232448, "trans90 shared memory");

constexpr int C64 = 64, I64 = 256, NHC64 = I64 / BH, NTHR64 = 256;
// sX (NW*8 KB) + 2x sR (NW*32 KB, double-buffered for overlapped TMA store) + resident W1a/W1b/W2 (96 KB) + LN params
template <int NW> constexpr int SMEM64_T = (NW * 64) * C64 * 2 + 2 * (NW * 64) * C64 * 4 + 3 * (NHC64 * 8192) + 2 * C64 * 4 + 64 + 1024;
static_assert(SMEM64_T<2> <= 232448 && SMEM64_T<3> <= 232448, "trans64_90 shared memory");

struct Params {
  CUtensorMap m1;            // W1 K-major f16 [2I (n)][C (k)]: dims {C, 2I, 1}, box {64, 64, 1}, 128B swizzle - or (W8) e4m3
                             // [I / 64 slices][64 a rows, 64 b rows][C (k)]: dims {C, 2I, 1}, box {128, 128, 1}
  CUtensorMap mx;            // the pair bf16 [rows][C]: box {64, 64, 1}; or f32 [rows][C]: box {32, 64, 1}, 128B swizzle
  CUtensorMap m2;            // W2 K-major f16 [C (n)][I (k)]: dims {I, C, 1}, box {64, 128, 1} (or {64, 64, 1} for C64), 128B swizzle
  __nv_bfloat16* x; float* xf; const float* gamma; const float* beta;
  long long rows; int tiles; float eps;
  float inv;                 // W8: 1 / (16 x W1's scale)
  const float* b1; const float* b2;   // (MODE 2: the two biases)
  bool pk = false;           // (opus: silu(a) b in packed f16x2 - AF3_TR_PK, default on)
};

#define TR90_DEVI __device__ __forceinline__
#if LF_TR90
TR90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
TR90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
TR90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
TR90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
TR90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
TR90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
TR90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
TR90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
TR90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
TR90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
TR90_DEVI void barSync(int id) { __syncwarp(); asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(id) : "memory"); }
template <int N> TR90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
TR90_DEVI void fenceR4(uint32_t (&a)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
// K-major rows of 128 bytes under the 128B swizzle, 8-row groups 1,024 B apart
TR90_DEVI uint64_t desc(uint32_t a) { return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62); }
// D[64 x 64 f32] += A[64 x 16] B[16 x 64], both shared-memory descriptors given as (lo, hi) and an immediate byte offset each (one
// 64-bit descriptor a k-step cost ESMFold2's kernel 22%)
template <int OFFA, int OFFB>
TR90_DEVI void mmaSS(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
    "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}
// (opus-55-opt-h100) mmaSS's first step of a chain: D = A B (scale-d 0) - no zeroed accumulators to feed it
template <int OFFA, int OFFB>
TR90_DEVI void mmaSS0(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
    "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 0, 1, 1, 0, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
}
// D[64 x 128 f32] += A[64 x 16, registers] B[16 x 128, descriptor (lo, hi) + offset]
template <int OFF>
TR90_DEVI void mmaRS(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// (opus-55-opt-h100) mmaRS's first step of a product: D = A B (scale-d 0), the accumulators need no zeroing
template <int OFF>
TR90_DEVI void mmaRS0(float (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, ds, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// D[64 x 64 f32] += A[64 x 16, registers] B[16 x 64, descriptor (lo, hi) + offset]
template <int OFF>
TR90_DEVI void mmaRS64(float (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
// 64-deep chain: A this warpgroup's [64][64] f16 tile, B a [64 n][64 k] f16 slice (first step overwrites acc)
TR90_DEVI void chain4(float (&acc)[32], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32), blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mmaSS0<0, 0>(acc, alo, ahi, blo, bhi); mmaSS<32, 32>(acc, alo, ahi, blo, bhi);
  mmaSS<64, 64>(acc, alo, ahi, blo, bhi); mmaSS<96, 96>(acc, alo, ahi, blo, bhi);
}
// D[64 x 128 f32] += A[64 x 32] B[32 x 128], e4m3, both shared-memory descriptors (lo, hi) and an immediate byte offset
template <int OFF>
TR90_DEVI void mmaSS8(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %68;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, 1, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFF >> 4));
}
// a 128-deep chain: A this warpgroup's rows of the tile (slabs 16 KB apart), B a [64 n][128 k] slice (chunks 8 KB apart)
template <int... Is>
TR90_DEVI void chain_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  // (the first step overwrites: the accumulators come in undefined)
  ([&] {
    if constexpr (Is == 0) mmaSS0<0, 0>(acc, alo, ahi, blo, bhi);
    else mmaSS<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32>(acc, alo, ahi, blo, bhi);
  }(), ...);
}
TR90_DEVI void chain(float (&acc)[32], uint64_t da, uint64_t db) {
  chain_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
TR90_DEVI uint32_t swz(uint32_t row, uint32_t colByte) { return row * 128u + ((((colByte >> 4) ^ (row & 7u)) << 4) | (colByte & 15u)); }
TR90_DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
TR90_DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
TR90_DEVI uint32_t packH(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
TR90_DEVI uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// silu(a) = a (1 + tanh(a / 2)) / 2: one special-function operation
TR90_DEVI float silu(float a) { float t; asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * a)); return a * fmaf(0.5f, t, 0.5f); }
#endif

// (opus) MSA attention's gated output projection + residual, then the MSA transition, one kernel (msaOutTrans64K): a warpgroup's tile
// is 64 alignment rows s of ONE token i - oh [h][i][s][8] is s-contiguous there - so the f32 msa rows between the two (68 MB at 261
// tokens, written and read back once each) stay in shared memory. Per tile: msa, gate and the 8 heads' oh by TMA; oh sigmoid(gate)
// rounded f16 (msa8::fromHeadsOutK's numbers) into an A tile; its 64x64 product with Wout (resident) added to msa in place; the
// transition's LayerNorm off those rows and trans64_90K's chain; the sum stored by TMA. Rows past S: zeros in, clipped out.
struct MotP {
  CUtensorMap m1, m2, mo, mm, mg, mh;      // W1, W2 (as run64), Wout K-major [64 n][64 k]; msa f32 {64, n, S} box {32, 1, 64};
                                           // gate f16 {64, n, S} box {64, 1, 64}; oh f16 {8, sc, 8 n} box {8, 64, 1}
  const float* gamma; const float* beta;
  const half* oh;
  int n, nsb, tiles, S; float eps;
};
template <int NW> constexpr int MOT_WG = 16384 + 8192 + 8192 + 8192;      // msa, gate, A tile, oh
template <int NW> constexpr int MOT_SMEM = NW * MOT_WG<NW> + 3 * (NHC64 * 8192) + 8192 + 2 * C64 * 4 + (2 * NW + 1) * 8 + 1024;
static_assert(MOT_SMEM<2> <= 232448 && MOT_SMEM<3> <= 232448, "msaOutTrans64 shared memory");
#if LF_TR90
TR90_DEVI void tma3c(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TR90_DEVI void pf3(const CUtensorMap* m, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];\n" :: "l"(m), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
#endif
#ifndef MOT_PF
#define MOT_PF 1
#endif
#ifndef MOT_BANK
#define MOT_BANK 2
#endif
// (MOT_BANK 2, ChatGPT's: the A tile's row r at row P(r), row bits 0 and 2 exchanged - self-inverse, keeps +8 - so the products'
// fragment row g is logical row P(g), and the residual's half-warp g = 0..3 lands on rows 0, 4, 2, 6: eight distinct chunks
// with nb as it was, no selects)
TR90_DEVI uint32_t motP(uint32_t r) { return MOT_BANK == 2 ? ((r & ~5u) | ((r & 1u) << 2) | ((r & 4u) >> 2)) : r; }
}  // namespace tr90
