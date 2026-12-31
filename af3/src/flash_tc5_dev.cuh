// flash_tc5_dev.cuh - flash_tc5's types and device helpers, for every file that compiles kernels. No kernel, no host state.
// flash8's attention on the B200's tcgen05 tensor cores (sm_100a): the grid/triangle attention a fold spends most of its
// trunk in, with flash8's contract - q and the gate f16 out of qkvg, k and v e4m3 (kv8, v transposed by fp8VtK), the
// pair bias f16 (already times log2 e), P e4m3 - and its precision: the same e4m3 operands, P in e4m3, the row sum by
// the MMA from P as rounded. On sm_100 flash8's mma.sync is the legacy path and its issue-bound softmax runs at half
// the RTX PRO 6000's rate (122 against 234 TFLOP/s at 2,048 tokens); here the products cost the softmax no issue at all.
//
// A block: one head, 128 queries, R grid rows sharing the bias tile. Warps 0..4R-1 the R rows' softmaxes (a thread a
// query: tensor memory's lane), warp 4R the products (one thread), warp 4R+1 the loads (TMA, one thread). Per tile of
// 64 keys and row r: S = bias + Q K^T into tensor memory - the bias ADDED BY THE MMA (an identity B over the bias tile
// as A, kind::f16), so the softmax never loads it - then the softmax reads S, P = 2^(s - ref) in e4m3 to shared memory,
// O += P V and the row sum += P 1 (an N=16 product against a ones operand: column 0 the sum). S and P double buffered;
// O rescaled lazily (FA4): ref = max - OFF, moved only where a tile's max passes the old by LAZY, P <= 2^(OFF+LAZY).
#pragma once
#include <array>
#include <cstdint>
#include <cuda.h>      // CUtensorMap (the encoder is reached through the runtime: no -lcuda)

namespace tc5a {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5A 1
#else
#define LF_TC5A 0
#endif
__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// instruction descriptors: dtype f32 (bit 4), atype/btype 0 (kind::f16: f16; kind::f8f6f4: e4m3), both K-major
__host__ __device__ constexpr uint32_t idesc(int M, int N) { return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24); }
// a shared-memory operand without swizzle: lbo the bytes between core matrices along K, sbo along M/N
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) | ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) |
         ((uint64_t)layout << 61);
}
// a K-major operand as TMA swizzles it (rows of 128, 64 or 32 bytes, 8-row groups sbo apart): the layout type, and a
// K step inside the swizzle atom is a byte offset added to the start (the atom's pattern follows the address)
constexpr uint32_t SW128 = 2, SW64 = 4, SW32 = 6;
template <int E = 0> __device__ __forceinline__ void mmaF16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
#if LF_TC5A
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
#endif
}
__device__ __forceinline__ void mmaF8(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
#if LF_TC5A
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
#endif
}
// A from tensor memory (a: its address - lane the row, 4 e4m3 a column)
__device__ __forceinline__ void mmaF8ts(uint32_t d, uint32_t a, uint64_t b, uint32_t id, bool acc) {
#if LF_TC5A
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;\n\t}\n"
               :: "r"(d), "r"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
#endif
}
__device__ __forceinline__ void mmaF16ts(uint32_t d, uint32_t a, uint64_t b, uint32_t id, bool acc) {
#if LF_TC5A
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n"
               :: "r"(d), "r"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
#endif
}
__device__ __forceinline__ void commit(uint64_t* m) {
#if LF_TC5A
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(m)) : "memory");
#endif
}
__device__ __forceinline__ void barInit(uint64_t* m, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(n) : "memory"); }
__device__ __forceinline__ void barArrive(uint64_t* m) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(m)) : "memory"); }
__device__ __forceinline__ void barExpect(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(m)), "r"(bytes) : "memory");
}
#ifndef TC_SUSPEND
#define TC_SUSPEND 0x989680
#endif
// (with a suspend-time hint: a waiting warp parks in the barrier unit instead of spinning on try_wait, whose loops took
// issue slots from the warps doing the work)
__device__ __forceinline__ void barWait(uint64_t* m, uint32_t parity) {
#if TC_SUSPEND
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(sa(m)), "r"(parity), "r"((uint32_t)TC_SUSPEND) : "memory");
#else
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra W;\n\t}\n"
               :: "r"(sa(m)), "r"(parity) : "memory");
#endif
}
__device__ __forceinline__ void fenceBefore() {
#if LF_TC5A
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#endif
}
__device__ __forceinline__ void fenceAfter() {
#if LF_TC5A
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#endif
}
__device__ __forceinline__ void fenceProxy() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// a 3-d TMA tile load into shared memory, completing on m
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
#if LF_TC5A
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(m)) : "memory");
#endif
}
#define LF_TC5A_R32(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
// 32 consecutive columns of this warp's 32 lanes (no wait: the caller waits once for several)
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
#if LF_TC5A
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];" : LF_TC5A_R32(r) : "r"(addr));
#endif
}
__device__ __forceinline__ void ld16(uint32_t addr, uint32_t* r) {
#if LF_TC5A
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]) : "r"(addr));
#endif
}
__device__ __forceinline__ void ld1(uint32_t addr, uint32_t& r) {
#if LF_TC5A
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=r"(r) : "r"(addr));
#endif
}
__device__ __forceinline__ void ldWait() {
#if LF_TC5A
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ void st32(uint32_t addr, const uint32_t* r) {
#if LF_TC5A
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
               :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
                  "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]),
                  "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]),
                  "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31]) : "memory");
#endif
}
__device__ __forceinline__ void st16(uint32_t addr, const uint32_t* r) {
#if LF_TC5A
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
               :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
                  "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]) : "memory");
#endif
}
__device__ __forceinline__ void st1(uint32_t addr, uint32_t r) {
#if LF_TC5A
  asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" :: "r"(addr), "r"(r) : "memory");
#endif
}
__device__ __forceinline__ void stWait() {
#if LF_TC5A
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
#endif
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}
__device__ __forceinline__ float2 sub2(float2 a, float b) {     // FADD2 (sm_100)
  uint64_t r, x = (uint64_t)__float_as_uint(a.y) << 32 | __float_as_uint(a.x), y = (uint64_t)__float_as_uint(-b) << 32 | __float_as_uint(-b);
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(x), "l"(y));
  return make_float2(__uint_as_float((uint32_t)r), __uint_as_float((uint32_t)(r >> 32)));
}
__device__ __forceinline__ float2 add2(float2 a, float2 b) {
  uint64_t r, x = (uint64_t)__float_as_uint(a.y) << 32 | __float_as_uint(a.x), y = (uint64_t)__float_as_uint(b.y) << 32 | __float_as_uint(b.x);
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(x), "l"(y));
  return make_float2(__uint_as_float((uint32_t)r), __uint_as_float((uint32_t)(r >> 32)));
}
__device__ __forceinline__ float2 fma2(float2 a, float2 b, float2 c) {    // FFMA2 (sm_100)
  uint64_t r, x = (uint64_t)__float_as_uint(a.y) << 32 | __float_as_uint(a.x), y = (uint64_t)__float_as_uint(b.y) << 32 | __float_as_uint(b.x),
              z = (uint64_t)__float_as_uint(c.y) << 32 | __float_as_uint(c.x);
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(r) : "l"(x), "l"(y), "l"(z));
  return make_float2(__uint_as_float((uint32_t)r), __uint_as_float((uint32_t)(r >> 32)));
}
// 2^d for a pair on the FMA pipe (FA4's trick, to share the exponentials with the MUFU unit, 16 a clock an SM): d rounded
// to n + f (f in [-1/2, 1/2]) by the 1.5 2^23 shift, 2^f a degree-2 minimax (relative error 1.7e-3 - P is e4m3, whose step
// is 2^-4), n added into the exponent by one IMAD of the shifted value's bits (its low bits are n, the rest shift out)
__device__ __forceinline__ float2 ex2emu2(float2 d) {
  d.x = fmaxf(d.x, -40.f); d.y = fmaxf(d.y, -40.f);
  const float2 t = add2(d, make_float2(12582912.f, 12582912.f));
  const float2 f = fma2(add2(t, make_float2(-12582912.f, -12582912.f)), make_float2(-1.f, -1.f), d);
  const float2 p = fma2(fma2(f, make_float2(0.2384158f, 0.2384158f), make_float2(0.70342298f, 0.70342298f)), f, make_float2(1.00044213f, 1.00044213f));
  return make_float2(__int_as_float(__float_as_int(t.x) * 0x800000 + __float_as_int(p.x)),
                     __int_as_float(__float_as_int(t.y) * 0x800000 + __float_as_int(p.y)));
}
__device__ __forceinline__ float ex2f(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
// two f32 to an e4m3 pair (lo the low byte)
__device__ __forceinline__ unsigned short e4m3x2(float lo, float hi) {
  unsigned short r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
// the position fp8VtK gives key lk of a 64-key group
__host__ __device__ constexpr int vtKeyPos(int lk) {
  return (lk & 32) + (lk & 16) + ((lk & 15) < 8 ? ((lk & 7) >> 1) * 4 + (lk & 1) : ((lk & 7) >> 1) * 4 + 2 + (lk & 1));
}
// the key pairs whose exponentials go to the FMA pipe (ex2emu2): one in eight - with the rows apart (TC_PERROW) the
// exponential unit is a limit: 363 -> 380 TFLOP/s at 2048 tokens, 405 -> 426 at 4096; one in four 372 / 414, three in
// eight 361 / 399, one in sixteen 376 / 420. (With the rows phase-locked every fraction was slower.)
#ifndef TC_EMU_PAIR
#define TC_EMU_PAIR(c) ((c) % 8 == 3)
#endif
constexpr int TQ = 128, TK = 64, OFF = 5;
constexpr float LAZY = 3.f;   // (P <= 2^(OFF + LAZY) = 256, inside e4m3's 448)
#ifdef TC_PROF
#define TCP_T(v) long long v = clock64()
#define TCP_ADD(w, slot, v0) atomicAdd(&tcProf[w][slot], (unsigned long long)(clock64() - (v0)))
#else
#define TCP_T(v)
#define TCP_ADD(w, slot, v0)
#endif
// per R (rows a block): TS load stages, SB S buffers. Tensor memory, columns: S [b][r] 64 each, O [r] 64 (48 used: O and
// the sum), P [r][2] 16 each (64 e4m3 a lane) - SB 64R + 64R + 32R within 512: R 2 with SB 2, R 3 with SB 1
template <int R> struct Cfg { static constexpr int SB = R >= 3 ? 1 : 2, TS = R >= 3 ? 5 : 7; };
// shared memory, bytes (every region 1024-aligned): Q [2][R] 4 KB; TS stages of { bias 16 KB, [R] { K 2 KB, V 2 KB, then
// 1 KB of ones rows - V's rows 32..47, row 32 all ones: one N=48 product gives O and the row sum } }; the identity B of
// the bias product (f16, N 64R x K 64: R identities stacked, core (n/8, k/8) at (k/8) 1024R + (n/8) 128) 8R KB; the last
// tile's key mask (A: f16 128 x 16, every row (1, 0, ...) - one core matrix read for every row group, sbo 0 - and B: f16
// 64 x 16, key k's first column 0 where k is a key, -30000 past n) 1 + 2 KB; the barriers
template <int R> struct Lay {
  static constexpr uint32_t Q = 0, STAGE = 16384 + R * 5120, ST = R * 8192, ID = ST + Cfg<R>::TS * STAGE, MA = ID + R * 8192,
                            MB = MA + 1024, BAR = MB + 2048, BYTES = BAR + 512;
};
#ifndef TC_PERROW
#define TC_PERROW 1   // a product warp a row (the rows drift apart): 2048 tokens 325 -> 363 TFLOP/s, 4096 361 -> 405 (test_flash_tc5)
#endif
template <int R> __host__ __device__ constexpr int tcWarps() { return TC_PERROW ? 5 * R + 1 : 4 * R + 2; }   // 4R softmax, the products (a warp, or one a row), the loads

// ---- the diffusion transformer's token attention on tcgen05 (flashTcH): flashGridHalf's contract at 48-wide heads -
// f16 q, k, v and gate out of qkvg ([sample][token][4W]), the f16 pair bias (times log2 e) shared by the samples, f16 P,
// scores in f32 - with flashTc's structure: a persistent block an SM over (head, 128 queries, 2 samples sharing the bias
// tile), the bias laid by the MMA for both, P in tensor memory, the sum by the PV product (ones rows after V^T).
// kind::f16 throughout: Q K^T three K16 steps (Q K-major, written by the softmax threads; K three 32B-swizzled 16-dim
// chunks by TMA), O += P V^T four (P from tensor memory, 8 columns a step; V^T 128B-swizzled rows, made by vtHK).
namespace th {
constexpr int D = 48, R = 2, SB = 2, TS = 3, TV = 3;   // TS stages of the S ring (bias, K), TV of the V ring
constexpr float LAZYH = 8.f;     // (P = 2^(s - max) <= 2^8 in f16; f16 keeps 2^-24 below the max)
// shared memory: Q [2][R] 12 KB; TS stages of the S ring { bias 16 KB, [R] K 3 x 2 KB }, freed once that tile's S products
// complete; TV of the V ring { [R] { V^T 6 KB, ones 2 KB } }, freed once its PV products do (one ring held a stage from
// its load to its PV - with S two tiles ahead, a 3-stage ring left the loads no lead: the products waited on them 36% of
// the time and the softmax on S 45%); the stacked identity 16 KB; the mask 3 KB; the barriers
struct Lay {
  static constexpr uint32_t Q = 0, STAGE = 16384 + R * 6144, VSTAGE = R * 8192, ST = 2 * R * 12288, VT = ST + TS * STAGE,
                            ID = VT + TV * VSTAGE, MA = ID + R * 8192, MB = MA + 1024, BAR = MB + 2048, BYTES = BAR + 512;
};
constexpr int WARPS = 4 * R + 3;   // 4R softmax, the S products, the PV products, the loads
}  // namespace th
using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
constexpr int TC_GROUP = 8;     // the block order's row groups
}  // namespace tc5a
