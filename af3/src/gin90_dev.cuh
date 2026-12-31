// gin90_dev.cuh - gin90's types and device helpers, for every file that compiles kernels. No kernel, no host state.
// gin90.cuh - the grid attention's input projection on Hopper (sm_90a), gridInK's contract (fusedtriangle.cuh) at 128 channels for a
// bf16 pair: out[row][512] = LN(pair row) Wq (q, k, v, gate; qb on the gate quarter) for the window's rows, f16, and - with `bias` - the
// pair bias LN(pair) Wb times log2 e into the flash kernel's [h][i][stride] layout. Persistent blocks of two warpgroups, 64 rows each:
// a 128-row tile LayerNormed into a shared f16 tile (the K-major A operand; the column direction's rows read transposed where they
// lie), the whole weight resident in shared memory (K-major, 128 KB, loaded once by TMA), four wgmma products of 128 columns a
// tile (m64n128k16, both operands in shared memory), each staged and stored as whole 16-byte pieces.
#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <utility>
#include "zstream.cuh"   // (#875: the pair stream's storage format)

namespace gin90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_GIN90 1
#else
#define LF_GIN90 0
#endif
constexpr int C = 128, NQ = 512, KS = C / 16, WB_B = 16 * C * 2;
// RW warpgroups a block (64 rows each: a tile is 64 RW rows) and NB resident weight blocks of 128 columns: four (q, k, v and the
// gate), or three where the gate is gout90's (fl90::GATE_OUT). Two warpgroups either way: a third fits the shared memory once the
// gate's quarter of the weight is gone, and was BEHIND - 384 threads are 170 registers each, and with two products in flight the
// chain of three kernels was 0.612 ms at 512 tokens, with one 0.512, against two warpgroups' 0.484 (test_gate90)
template <int RW, int NB, bool K8 = false, bool Q8 = false> struct Lay {
  static constexpr int BM = 64 * RW, NTHR = 128 * RW, XS = BM * 128, WS = NB * 16384;      // (a slab of the tile, a k-chunk of the weight)
  // NB==3 && K8 && Q8: all 3 outputs fit non-overlapping in 32 KB/WG (8 KB Q8 + 8 KB K8 + 16 KB V -> wait_group.read 2)
  static constexpr int X_B = 2 * XS, W_B = 2 * WS, YS_WG = (NB == 3 && K8 && Q8) ? 32768 : 16384, YS_B = RW * YS_WG;
  static constexpr int SMEM = X_B + W_B + WB_B + YS_B + 2 * C * 4 + 64 + 1024;
};
static_assert(Lay<2, 4>::SMEM <= 232448 && Lay<2, 3, true, true>::SMEM <= 232448, "gin90 shared memory");

struct Params {
  CUtensorMap mw;            // Wq K-major f16 [NQ (n)][C (k)]: dims {C, NQ, 1}, box {64, 128, 1}, 128B swizzle
  CUtensorMap mo;            // out f16 [window rows][NQ]: dims {NQ, rows, 1}, box {64, 64, 1}, 128B swizzle (the staged halves)
  CUtensorMap mo8;           // K8: out as bytes [window rows][2 NQ]: box {128, 64, 1}, unswizzled (the keys' e4m3 block)
  CUtensorMap mwb;           // Wb K-major f16 [16 (n)][C (k)]: dims {C, 16, 1}, box {64, 16, 1}, 128B swizzle
  const __nv_bfloat16* pair; const float* gamma; const float* beta; const float* qb; half* out; half* bias;
  size_t q0, rows, wlo, wRows;
  int n, heads, stride, tiles; bool tr, swap;
  float q8s;                 // Q8: the queries' e4m3 scale
  float qhs = 0.f;           // QH: the f16 queries' scale (0 = unscaled; flash90.cuh's QH)
  float vs = 1.f;            // V epilogue scale (power of two, undone in flash90 PV_HACC write-out)
};

#define GIN90_DEVI __device__ __forceinline__
#if LF_GIN90
// D[64 x 128 f32] += A[64 x 16] B[16 x 128], both shared-memory descriptors given as (lo, hi) and an immediate byte offset each
template <int OFFA, int OFFB, int SD = 1>
GIN90_DEVI void mmaSS(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
    "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, da, db, %70, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4), "n"(SD));
}
template <int OFFA, int OFFB, int SD = 1>
GIN90_DEVI void mmaSS16(float (&d)[8], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %8, %12;\nadd.u32 lb, %10, %13;\n"
    "mov.b64 da, {la, %9};\nmov.b64 db, {lb, %11};\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7}, da, db, %14, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4), "n"(SD));
}
// a 128-deep chain: A this warpgroup's rows of the tile (slabs 16 KB apart), B 128 weight columns (k-chunks 64 KB apart; BLK the block)
template <int BLK, int XS, int WS, int... Is>
GIN90_DEVI void chain_(float (&acc)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mmaSS<(Is >> 2) * XS + (Is & 3) * 32, (Is >> 2) * WS + BLK * 16384 + (Is & 3) * 32, (Is == 0 ? 0 : 1)>(acc, alo, ahi, blo, bhi), ...);
}
template <int BLK, int XS, int WS> GIN90_DEVI void chain(float (&acc)[64], uint64_t da, uint64_t db) {
  chain_<BLK, XS, WS>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
template <int XS, int... Is>
GIN90_DEVI void chainB_(float (&acc)[8], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mmaSS16<(Is >> 2) * XS + (Is & 3) * 32, (Is >> 2) * 2048 + (Is & 3) * 32, (Is == 0 ? 0 : 1)>(acc, alo, ahi, blo, bhi), ...);
}
template <int XS> GIN90_DEVI void chainB(float (&acc)[8], uint64_t da, uint64_t db) {
  chainB_<XS>(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
#endif
}  // namespace gin90
