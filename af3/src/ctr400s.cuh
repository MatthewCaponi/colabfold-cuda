// ctr400s.cuh - the 16-bit triangle contraction on 400/416-row planes (Bench7 400 tokens + off-grid 416)
// on Hopper, in place of cuBLASLt's batched GEMM (nvjet 144x128, 53 us standalone):
//   p[c][r][s] = alpha sum_k x[c][r][k] y[c][s][k]   (x, y bf16 [C][ld][ld], K contiguous; p bf16, not in place; f32 accumulation)
// A persistent warp-specialised wgmma GEMM: output tiles of 128 rows x 208 columns (400 = 2 x 208 - 16, 416 = 2 x 208: the columns
// past the plane are TMA zeros and are not stored; 208 columns are 416 bytes, so every stored row starts on a 32-byte sector), K in
// 64-wide tiles under the 128B swizzle through a ring of [x 128 x 64 | y 208 x 64] stages. One loader thread; two consumer warpgroups
// each multiply 64 rows of the tile against the whole y tile (m64n208k16) and stage their 64 x 208 product for a TMA store that drains
// under the next tile's main loop. The products are the same f32 sums in the same k order as cuBLASLt's: the bytes are equal.
// (#280 Travis Pinney: extend to np=416; #1016 WARP / Stanislav S Moroz / Travis Pinney: constexpr LAST_KS cuts zero-padded tail
//  k-steps (1 at 400, 2 at 416), XOR tile decode balances L2, and mt==3 tail rows 384..415 skip the idle WG with alternating owner.)
#pragma once
#include "tc8_90.cuh"
#ifndef CTR_DEVI
#define CTR_DEVI __device__ __forceinline__
#endif
#include "ctrS_mma.inc"

namespace ctr4s {
using namespace tc8;
#ifndef CTR_DEVI
#define CTR_DEVI __device__ __forceinline__
#endif
#if LF_TC8
using namespace ::ctrSm;
#endif
constexpr int BM = 128, BN = 208, A_T = BM * 128, B_T = BN * 128, STAGE = A_T + B_T, STG = BM * BN * 2;
constexpr int NST_FIT = (232448 - 1024 - 512 - STG) / STAGE;
constexpr int NST = NST_FIT > 8 ? 8 : NST_FIT;           // (4 stages)
constexpr int OFF_C = NST * STAGE, OFF_BAR = OFF_C + STG;
constexpr int SMEM = OFF_BAR + (2 * NST) * 8 + 1024;
static_assert(NST >= 2 && SMEM <= 232448 && (B_T % 1024) == 0, "ctr4s shared memory");
struct Params { CUtensorMap ma, mb, mp; int MT, NT, tiles, kt, trig; float alpha; };
inline int ON = 1;      // (--ctr400=0: cuBLASLt as before)
inline bool applies(int np, int m) { return m <= 0 && (np == 400 || np == 416) && hopperKernels(); }
#if LF_TC8
template <int LAST_KS = 4>
__global__ void __launch_bounds__(384, 1) contract4sK(const __grid_constant__ Params p) {
  static_assert(LAST_KS >= 1 && LAST_KS <= 4, "ctr4s LAST_KS");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mp);
    for (int i = 0; i < NST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  const int per = p.MT * p.NT;
  auto decodeTile = [&](int t, int& c, int& mt, int& nt) __attribute__((always_inline)) {
    c = t / per;
    const int r = t - c * per;
    if (p.MT == 4 && p.NT == 2) {
      nt = (r >> 2) & 1;
      mt = (r & 3) ^ (nt << 1) ^ (c & 1);
    } else {
      mt = r / p.NT;
      nt = r - mt * p.NT;
    }
  };
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int slot = 0, lap = 0, cnt = 0;
      for (int t = blockIdx.x; t < p.tiles; t += gridDim.x) {
        int c, mt, nt;
        decodeTile(t, c, mt, nt);
        for (int kt = 0; kt < p.kt; ++kt) {
          if (cnt >= NST) barWait(empty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE);
          barExpect(full + slot, (uint32_t)STAGE);
          tma3(st, &p.ma, full + slot, kt * 64, mt * BM, c);
          tma3(st + A_T, &p.mb, full + slot, kt * 64, nt * BN, c);
          ++cnt; slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = wiw == 0 && lane == 0;
  uint8_t* stg = smem + OFF_C + w * (64 * BN * 2);
  const float al = p.alpha;
  int slot = 0, lap = 0, pass = 0;
  bool stored = false;
  for (int t = blockIdx.x; t < p.tiles; t += gridDim.x, ++pass) {
    int c, mt, nt;
    decodeTile(t, c, mt, nt);
    const bool isTail = (mt == 3);
    const int owner = isTail ? ((pass >> 2) & 1) : w;
    if (isTail && w != owner) {
      for (int kt = 0; kt < p.kt; ++kt) {
        if (lead) { barWait(full + slot, (uint32_t)(lap & 1)); barArrive(empty + slot); }
        slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      continue;
    }
    const int aRowW = isTail ? 0 : w;
    float d[BN / 2];
    const int ktFull = (LAST_KS < 4) ? (p.kt - 1) : p.kt;
    for (int kt = 0; kt < ktFull; ++kt) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(aRowW * 64 * 128), b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) smmaN<BN>(kt == 0 && ks == 0, d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      }
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    if constexpr (LAST_KS < 4) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(aRowW * 64 * 128), b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
#pragma unroll
      for (int ks = 0; ks < LAST_KS; ++ks) smmaN<BN>(ktFull == 0 && ks == 0, d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (ktFull >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      }
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      uint32_t* row = reinterpret_cast<uint32_t*>(stg + (16 * wiw + g + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
        row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (lead) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(stg)), "r"(nt * BN), "r"(mt * BM + 64 * aRowW), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}
#else
template <int LAST_KS = 4>
__global__ void contract4sK(const __grid_constant__ Params p) {}
#endif
// P[r][s] = alpha sum_k x[r][k] y[s][k] per channel on 400/416-row planes (rows np apart, p apart from x and y); false elsewhere
inline bool contract(int np, int m, size_t cs, int C, float alpha, const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* p, int trig) {
  if (!ON || !applies(np, m)) return false;
  const int n = np;
  Params q;
  const std::array<uint64_t, 3> dims = { (uint64_t)n, (uint64_t)n, (uint64_t)C };
  const std::array<uint64_t, 2> str = { (uint64_t)np * 2, (uint64_t)cs * 2 };
  const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  q.ma = tc5a::map3(T, x, dims, str, { 64, (uint32_t)BM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mb = tc5a::map3(T, y, dims, str, { 64, (uint32_t)BN, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mp = tc5a::map3(T, p, dims, str, { (uint32_t)BN, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  q.MT = (n + BM - 1) / BM; q.NT = (n + BN - 1) / BN; q.tiles = C * q.MT * q.NT; q.kt = (n + 63) / 64;
  q.trig = trig; q.alpha = alpha;
  static const int sms = [] { int dev = 0, k = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&k, cudaDevAttrMultiProcessorCount, dev)); return k; }();
  if (n == 400) {
    static LF_TLS bool attr400 = false;
    if (!attr400) { smemAttrNamed(contract4sK<1>, (size_t)SMEM, "ctr4s::contract4sK<1>"); attr400 = true; }
    pdlLaunch(contract4sK<1>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
  } else if (n == 416) {
    static LF_TLS bool attr416 = false;
    if (!attr416) { smemAttrNamed(contract4sK<2>, (size_t)SMEM, "ctr4s::contract4sK<2>"); attr416 = true; }
    pdlLaunch(contract4sK<2>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
  } else {
    static LF_TLS bool attr4 = false;
    if (!attr4) { smemAttrNamed(contract4sK<4>, (size_t)SMEM, "ctr4s::contract4sK<4>"); attr4 = true; }
    pdlLaunch(contract4sK<4>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
  }
  return true;
}

// ---- (16a2 --no-fp8 --approx=2 pb8): 100% BF16->FP32 HGMMA triangle contraction writing 1 B E4M3 output ----
// All dot products & accumulations remain BF16/FP32 (QGMMA=0). Per-element raw-FP32 max.NaN.f32 guard
// checks NaN, +/-Inf, and |v| > 448 BEFORE saturating E4M3 pack, setting *pvOvf = 1u to trigger wider BF16 redo.
struct ParamsPb8 {
  CUtensorMap ma, mb, mp;
  int MT, NT, tiles, kt, trig;
  float alpha;
  const float* dScale;
  unsigned* pvOvf;
};
struct ParamsPb8Tail {
  CUtensorMap ma, mat, mb, mp;
  int tiles, trig;
  float alpha;
  const float* dScale;
  unsigned* pvOvf;
};
constexpr int STG_PB8 = BM * BN;
constexpr int OFF_C_PB8 = NST * STAGE, OFF_BAR_PB8 = OFF_C_PB8 + STG_PB8;
constexpr int SMEM_PB8 = OFF_BAR_PB8 + (2 * NST) * 8 + 1024;
static_assert(SMEM_PB8 <= 232448, "ctr4s pb8 shared memory");

constexpr int TL_SMEM = NST * (144 * 128 + B_T) + STG_PB8 + 64 * BN + 2 * NST * 8 + 1024;
static_assert(TL_SMEM <= 232448, "contractPb8TailK shared memory");
inline bool pb8Applies(int np, int L) {
  if (!hopperKernels()) return false;
  return L >= 384 && L <= 3 * BN && (np % 16) == 0 && L <= np;
}

#if LF_TC8
CTR_DEVI uint16_t packE4x2(float lo, float hi) {
  uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo)); return r;
}
CTR_DEVI float fmaxNan(float a, float b) {
  float r; asm("max.NaN.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b)); return r;
}

// AF3_TRI16_PB8_PAIR: 0 original, 1 pair adjacent groups, 2 also swap odd-lane stores.
// Keep the raw max checks in column order in all three specializations.
template <int WIDTH, int PAIR>
CTR_DEVI void storePb8(uint32_t* row32, bool oddQ, float al, const float* d,
                       float& mx0, float& mx1, float& mx2, float& mx3) {
  static_assert(PAIR == 1 || PAIR == 2, "invalid paired PB8 mode");
  static_assert(WIDTH % 16 == 0, "paired PB8 needs adjacent column groups");
  // One shuffle carries two packed halves. Each PRMT joins our half to
  // its peer's. Swapping both selectors and addresses preserves the bytes.
  const bool swap = PAIR == 2 && oddQ;
  const unsigned pick0 = oddQ ? (swap ? 0x3276u : 0x1054u) : 0x5410u;
  const unsigned pick1 = oddQ ? (swap ? 0x1054u : 0x3276u) : 0x7632u;
  const unsigned flip = swap ? 2u : 0u;
#pragma unroll
  for (int b = 0; b < WIDTH / 16; ++b) {
    unsigned low[2], high[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int z = 8 * b + 4 * k;
      const float v00 = al * d[z], v01 = al * d[z + 1];
      const float v10 = al * d[z + 2], v11 = al * d[z + 3];
      mx0 = fmaxNan(mx0, fabsf(v00)); mx1 = fmaxNan(mx1, fabsf(v01));
      mx2 = fmaxNan(mx2, fabsf(v10)); mx3 = fmaxNan(mx3, fabsf(v11));
      low[k] = packE4x2(v00, v01);
      high[k] = packE4x2(v10, v11);
    }
    const unsigned lo = low[0] | (low[1] << 16);
    const unsigned hi = high[0] | (high[1] << 16);
    const unsigned own = oddQ ? hi : lo;
    const unsigned other = __shfl_xor_sync(~0u, oddQ ? lo : hi, 1);
    unsigned first, second;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(first) : "r"(own), "r"(other), "r"(pick0));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(second) : "r"(own), "r"(other), "r"(pick1));
    row32[4 * b + flip] = first;
    row32[4 * b + (2 - flip)] = second;
  }
}

template <int LAST_KS = 1, int PAIR = 0>
__global__ void __launch_bounds__(384, 1) contract4sPb8K(const __grid_constant__ ParamsPb8 p) {
  static_assert(LAST_KS >= 1 && LAST_KS <= 4, "ctr4sPb8 LAST_KS");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR_PB8);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mp);
    for (int i = 0; i < NST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  const int per = p.MT * p.NT;
  auto decodeTile = [&](int t, int& c, int& mt, int& nt) __attribute__((always_inline)) {
    c = t / per;
    const int r = t - c * per;
    if (p.MT == 4 && p.NT == 2) {
      nt = (r >> 2) & 1;
      mt = (r & 3) ^ (nt << 1) ^ (c & 1);
    } else {
      mt = r / p.NT;
      nt = r - mt * p.NT;
    }
  };
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int slot = 0, lap = 0, cnt = 0;
      for (int t = blockIdx.x; t < p.tiles; t += gridDim.x) {
        int c, mt, nt;
        decodeTile(t, c, mt, nt);
        for (int kt = 0; kt < p.kt; ++kt) {
          if (cnt >= NST) barWait(empty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE);
          barExpect(full + slot, (uint32_t)STAGE);
          tma3(st, &p.ma, full + slot, kt * 64, mt * BM, c);
          tma3(st + A_T, &p.mb, full + slot, kt * 64, nt * BN, c);
          ++cnt; slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = wiw == 0 && lane == 0;
  uint8_t* stg = smem + OFF_C_PB8 + w * (64 * BN);
  const float al = p.alpha * (p.dScale ? *p.dScale : 1.f);
  int slot = 0, lap = 0, pass = 0;
  bool stored = false;
  float mx0 = 0.f, mx1 = 0.f, mx2 = 0.f, mx3 = 0.f;
  for (int t = blockIdx.x; t < p.tiles; t += gridDim.x, ++pass) {
    int c, mt, nt;
    decodeTile(t, c, mt, nt);
    const bool isTail = (mt == 3);
    const int owner = isTail ? ((pass >> 2) & 1) : w;
    if (isTail && w != owner) {
      for (int kt = 0; kt < p.kt; ++kt) {
        if (lead) { barWait(full + slot, (uint32_t)(lap & 1)); barArrive(empty + slot); }
        slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
      }
      asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
      continue;
    }
    const int aRowW = isTail ? 0 : w;
    float d[BN / 2];
    const int ktFull = (LAST_KS < 4) ? (p.kt - 1) : p.kt;
    for (int kt = 0; kt < ktFull; ++kt) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(aRowW * 64 * 128), b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) smmaN<BN>(kt == 0 && ks == 0, d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      }
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    if constexpr (LAST_KS < 4) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(aRowW * 64 * 128), b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
#pragma unroll
      for (int ks = 0; ks < LAST_KS; ++ks) smmaN<BN>(ktFull == 0 && ks == 0, d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (ktFull >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      }
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    const bool oddQ = (q & 1) != 0;
    uint32_t* row32 = reinterpret_cast<uint32_t*>(stg + (16 * wiw + g + (oddQ ? 8 : 0)) * BN + ((q >> 1) * 4));
    if constexpr (PAIR == 0) {
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const float v00 = al * d[4 * j + 0], v01 = al * d[4 * j + 1];
        const float v10 = al * d[4 * j + 2], v11 = al * d[4 * j + 3];
        mx0 = fmaxNan(mx0, fabsf(v00)); mx1 = fmaxNan(mx1, fabsf(v01));
        mx2 = fmaxNan(mx2, fabsf(v10)); mx3 = fmaxNan(mx3, fabsf(v11));
        const uint16_t e0 = packE4x2(v00, v01);
        const uint16_t e1 = packE4x2(v10, v11);
        const uint32_t peer = __shfl_xor_sync(~0u, (uint32_t)(oddQ ? e0 : e1), 1);
        row32[2 * j] = oddQ ? (peer | ((uint32_t)e1 << 16)) : ((uint32_t)e0 | (peer << 16));
      }
    } else {
      storePb8<BN, PAIR>(row32, oddQ, al, d, mx0, mx1, mx2, mx3);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (lead) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(stg)), "r"(nt * BN), "r"(mt * BM + 64 * aRowW), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
  }
  const float tileMx = fmaxNan(fmaxNan(mx0, mx1), fmaxNan(mx2, mx3));
  if (!(tileMx <= 448.f) && p.pvOvf) atomicOr(p.pvOvf, 1u);
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}

// (AF3_PB8_TAIL=0: the tiles as before) L = 385..400: the 1..16 rows past 384 ride on the row tile 256..383, whose y tile is in shared memory anyway, so a
// channel is 6 tiles, not 8, and y is read three times, not four. One warpgroup (they take turns) adds the tail as its transpose:
// y rows as M in four 64-row blocks (0, 64, 128, 144), the 16 x rows as N = 16. Same k order. (role swap: ChatGPT)
constexpr int TL_A = 144 * 128, TL_STAGE = TL_A + B_T, TL_OC = NST * TL_STAGE, TL_OT = TL_OC + STG_PB8, TL_OBAR = TL_OT + 64 * BN;
CTR_DEVI void smma16(bool first, float* d, uint64_t da, uint64_t db) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
    : "l"(da), "l"(db), "r"(first ? 0 : 1));
}
template <int PAIR>
__global__ void __launch_bounds__(384, 1) contractPb8TailK(const __grid_constant__ ParamsPb8Tail p) {
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + TL_OBAR);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mat, &p.mb, &p.mp);
    for (int i = 0; i < NST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  constexpr int KT = 7;
  // (rotated by the channel: 132 blocks are 22 channels, so a block meets the longer tile once in three)
  auto decodeTile = [&](int t, int& c, int& mt, int& nt) __attribute__((always_inline)) {
    c = t / 6;
    const int r = t - c * 6;
    nt = r >= 3;
    mt = (r - 3 * nt + c) % 3;
  };
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int slot = 0, lap = 0, cnt = 0;
      for (int t = blockIdx.x; t < p.tiles; t += gridDim.x) {
        int c, mt, nt;
        decodeTile(t, c, mt, nt);
        for (int kt = 0; kt < KT; ++kt) {
          if (cnt >= NST) barWait(empty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * TL_STAGE);
          barExpect(full + slot, (uint32_t)((mt == 2 ? TL_A : A_T) + B_T));
          tma3(st, mt == 2 ? &p.mat : &p.ma, full + slot, kt * 64, mt * BM, c);
          tma3(st + TL_A, &p.mb, full + slot, kt * 64, nt * BN, c);
          ++cnt; slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = wiw == 0 && lane == 0;
  uint8_t* stg = smem + TL_OC + w * (64 * BN);
  uint8_t* stT = smem + TL_OT;
  const float al = p.alpha * (p.dScale ? *p.dScale : 1.f);
  int slot = 0, lap = 0, pass = 0;
  // Both warpgroups stage the tail in stT. They may take turns only where a block's tails are three tiles apart (a stride of 6 m tiles,
  // m no multiple of 3: 132 and 114 blocks); elsewhere warpgroup 0 keeps it, and its own read wait covers the reuse. (found by ChatGPT)
  const bool turns = gridDim.x % 6 == 0 && gridDim.x % 18 != 0;
  bool stored = false;
  float mx0 = 0.f, mx1 = 0.f, mx2 = 0.f, mx3 = 0.f;
  auto tile = [&]<bool TAIL>(int c, int mt, int nt) __attribute__((always_inline)) {
    float d[BN / 2], e[TAIL ? 32 : 1];
    for (int kt = 0; kt < KT; ++kt) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t s0 = su(smem) + (uint32_t)(slot * TL_STAGE), a0 = s0 + (uint32_t)(w * 64 * 128), b0 = s0 + TL_A, x0 = s0 + A_T;
      auto step = [&](int ks) __attribute__((always_inline)) {
        smmaN<BN>(kt == 0 && ks == 0, d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
        if constexpr (TAIL) {
#pragma unroll
          for (int b = 0; b < 4; ++b) smma16(kt == 0 && ks == 0, e + 8 * b, desc128(b0 + (b == 3 ? 144 : 64 * b) * 128 + ks * 32), desc128(x0 + ks * 32));
        }
      };
      step(0);
      if (kt < KT - 1) { step(1); step(2); step(3); }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kt >= 1) {
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      }
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    if constexpr (TAIL) {
#pragma unroll
      for (int i = 0; i < 32; ++i) { asm volatile("" : "+f"(e[i]) :: "memory"); }
    }
    if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    const bool oddQ = (q & 1) != 0;
    uint32_t* row32 = reinterpret_cast<uint32_t*>(stg + (16 * wiw + g + (oddQ ? 8 : 0)) * BN + ((q >> 1) * 4));
    storePb8<BN, PAIR == 0 ? 1 : PAIR>(row32, oddQ, al, d, mx0, mx1, mx2, mx3);
    if constexpr (TAIL) {
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        if (b == 3 && wiw != 3) break;                  // (columns 144..191 are block 2's)
        const int col = (b == 3 ? 144 : 64 * b) + 16 * wiw + g;
#pragma unroll
        for (int z = 0; z < 4; ++z) {                   // z: n half (8 rows), then the m row g or g + 8
          const float v0 = al * e[8 * b + 2 * z], v1 = al * e[8 * b + 2 * z + 1];
          mx0 = fmaxNan(mx0, fabsf(v0)); mx1 = fmaxNan(mx1, fabsf(v1));
          const uint16_t h = packE4x2(v0, v1);
          uint8_t* o = stT + (8 * (z >> 1) + 2 * q) * BN + col + 8 * (z & 1);
          o[0] = (uint8_t)h; o[BN] = (uint8_t)(h >> 8);
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (lead) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(stg)), "r"(nt * BN), "r"(mt * BM + 64 * w), "r"(c) : "memory");
      if constexpr (TAIL) asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(stT)), "r"(nt * BN), "r"(384), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
  };
  for (int t = blockIdx.x; t < p.tiles; t += gridDim.x, ++pass) {
    int c, mt, nt;
    decodeTile(t, c, mt, nt);
    if (mt == 2 && w == (turns ? ((pass / 3) & 1) : 0)) tile.template operator()<true>(c, mt, nt);
    else tile.template operator()<false>(c, mt, nt);
  }
  const float tileMx = fmaxNan(fmaxNan(mx0, mx1), fmaxNan(mx2, mx3));
  if (!(tileMx <= 448.f) && p.pvOvf) atomicOr(p.pvOvf, 1u);
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}

template <int BN_G, int NST_G, int LAST_KS, int PAIR = 0>
__global__ void __launch_bounds__(384, 1) ctrPb8GeneralK(const __grid_constant__ ParamsPb8 p) {
  static_assert(LAST_KS >= 1 && LAST_KS <= 4 && (BN_G % 16) == 0, "ctrPb8GeneralK shape");
  constexpr int A_TG = BM * 128, B_TG = BN_G * 128, STAGE_G = A_TG + B_TG, STG_G = BM * BN_G;
  constexpr int OFF_CG = NST_G * STAGE_G, OFF_BARG = OFF_CG + STG_G;
  static_assert(OFF_BARG + (2 * NST_G) * 8 + 1024 <= 232448, "ctrPb8GeneralK SMEM");
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BARG);
  uint64_t* empty = full + NST_G;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mp);
    for (int i = 0; i < NST_G; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  const int per = p.MT * p.NT;
  auto decodeTile = [&](int t, int& c, int& mt, int& nt) __attribute__((always_inline)) {
    c = t / per;
    const int r = t - c * per;
    const int nt0 = r / p.MT;
    const int mtRaw = r - nt0 * p.MT;
    mt = (nt0 & 1) ? (p.MT - 1 - mtRaw) : mtRaw;
    nt = nt0;
  };
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int slot = 0, lap = 0, cnt = 0;
      for (int t = blockIdx.x; t < p.tiles; t += gridDim.x) {
        int c, mt, nt;
        decodeTile(t, c, mt, nt);
        for (int kt = 0; kt < p.kt; ++kt) {
          if (cnt >= NST_G) barWait(empty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE_G);
          barExpect(full + slot, (uint32_t)STAGE_G);
          tma3(st, &p.ma, full + slot, kt * 64, mt * BM, c);
          tma3(st + A_TG, &p.mb, full + slot, kt * 64, nt * BN_G, c);
          ++cnt; slot = (slot + 1 == NST_G) ? 0 : slot + 1; lap += (slot == 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = wiw == 0 && lane == 0;
  uint8_t* stg = smem + OFF_CG + w * (64 * BN_G);
  const float al = p.alpha * (p.dScale ? *p.dScale : 1.f);
  int slot = 0, lap = 0;
  bool stored = false;
  float mx0 = 0.f, mx1 = 0.f, mx2 = 0.f, mx3 = 0.f;
  for (int t = blockIdx.x; t < p.tiles; t += gridDim.x) {
    int c, mt, nt;
    decodeTile(t, c, mt, nt);
    float d[BN_G / 2];
    {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE_G) + (uint32_t)(w * 64 * 128), b0 = su(smem) + (uint32_t)(slot * STAGE_G + A_TG);
      smmaN<BN_G>(true,  d, desc128(a0),      desc128(b0));
      smmaN<BN_G>(false, d, desc128(a0 + 32), desc128(b0 + 32));
      smmaN<BN_G>(false, d, desc128(a0 + 64), desc128(b0 + 64));
      smmaN<BN_G>(false, d, desc128(a0 + 96), desc128(b0 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      slot = (slot + 1 == NST_G) ? 0 : slot + 1; lap += (slot == 0);
    }
    const int ktFull = (LAST_KS < 4) ? (p.kt - 1) : p.kt;
    for (int kt = 1; kt < ktFull; ++kt) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE_G) + (uint32_t)(w * 64 * 128), b0 = su(smem) + (uint32_t)(slot * STAGE_G + A_TG);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) smmaN<BN_G>(false, d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + (slot == 0 ? NST_G - 1 : slot - 1));
      slot = (slot + 1 == NST_G) ? 0 : slot + 1; lap += (slot == 0);
    }
    if constexpr (LAST_KS < 4) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE_G) + (uint32_t)(w * 64 * 128), b0 = su(smem) + (uint32_t)(slot * STAGE_G + A_TG);
#pragma unroll
      for (int ks = 0; ks < LAST_KS; ++ks) smmaN<BN_G>(false, d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + (slot == 0 ? NST_G - 1 : slot - 1));
      slot = (slot + 1 == NST_G) ? 0 : slot + 1; lap += (slot == 0);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + (slot == 0 ? NST_G - 1 : slot - 1));
#pragma unroll
    for (int i = 0; i < BN_G / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    const bool oddQ = (q & 1) != 0;
    uint32_t* row32 = reinterpret_cast<uint32_t*>(stg + (16 * wiw + g + (oddQ ? 8 : 0)) * BN_G + ((q >> 1) * 4));
    if constexpr (PAIR == 0) {
#pragma unroll
      for (int j = 0; j < BN_G / 8; ++j) {
        const float v00 = al * d[4 * j + 0], v01 = al * d[4 * j + 1];
        const float v10 = al * d[4 * j + 2], v11 = al * d[4 * j + 3];
        mx0 = fmaxNan(mx0, fabsf(v00)); mx1 = fmaxNan(mx1, fabsf(v01));
        mx2 = fmaxNan(mx2, fabsf(v10)); mx3 = fmaxNan(mx3, fabsf(v11));
        const uint16_t e0 = packE4x2(v00, v01);
        const uint16_t e1 = packE4x2(v10, v11);
        const uint32_t peer = __shfl_xor_sync(~0u, (uint32_t)(oddQ ? e0 : e1), 1);
        row32[2 * j] = oddQ ? (peer | ((uint32_t)e1 << 16)) : ((uint32_t)e0 | (peer << 16));
      }
    } else {
      storePb8<BN_G, PAIR>(row32, oddQ, al, d, mx0, mx1, mx2, mx3);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (lead) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(stg)), "r"(nt * BN_G), "r"(mt * BM + 64 * w), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
  }
  const float tileMx = fmaxNan(fmaxNan(mx0, mx1), fmaxNan(mx2, mx3));
  if (!(tileMx <= 448.f) && p.pvOvf) atomicOr(p.pvOvf, 1u);
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
}
#else
template <int LAST_KS = 1, int PAIR = 0>
__global__ void contract4sPb8K(const __grid_constant__ ParamsPb8 p) {}
template <int BN_G, int NST_G, int LAST_KS, int PAIR = 0>
__global__ void ctrPb8GeneralK(const __grid_constant__ ParamsPb8 p) {}
template <int PAIR>
__global__ void contractPb8TailK(const __grid_constant__ ParamsPb8Tail p) {}
#endif

template <int BN_G, int LAST_KS, int PAIR>
inline void launchPb8General(const ParamsPb8& q, int sms) {
  constexpr int SMEM_G = 4 * (BM * 128 + BN_G * 128) + BM * BN_G + 8 * 8 + 1024;
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((ctrPb8GeneralK<BN_G, 4, LAST_KS, PAIR>), (size_t)SMEM_G, "ctr4s::ctrPb8GeneralK"); attr = true; }
  pdlLaunch((ctrPb8GeneralK<BN_G, 4, LAST_KS, PAIR>), dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM_G, q);
}

template <int PAIR>
inline bool contractPb8Impl(int np, int L, size_t cs, int C, float alpha, const __nv_bfloat16* x, const __nv_bfloat16* y,
                            uint8_t* p, const float* dScale, unsigned* pvOvf, int trig) {
  static const int sms = [] { int dev = 0, k = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&k, cudaDevAttrMultiProcessorCount, dev)); return k; }();
  const std::array<uint64_t, 3> dims = { (uint64_t)L, (uint64_t)L, (uint64_t)C };
  const std::array<uint64_t, 2> str16 = { (uint64_t)np * 2, (uint64_t)cs * 2 };
  const std::array<uint64_t, 2> str8  = { (uint64_t)np, (uint64_t)cs };
  const int lastKs = ((L - 1) % 64) / 16 + 1;
  static const bool tailOn = !(getenv("AF3_PB8_TAIL") && !atoi(getenv("AF3_PB8_TAIL")));
  if (tailOn && L > 384 && L <= 400) {
    ParamsPb8Tail z{};
    z.ma  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, str16, { 64, (uint32_t)BM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    z.mat = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, str16, { 64, 144, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    z.mb  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, str16, { 64, (uint32_t)BN, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    z.mp  = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, p, dims, str8, { (uint32_t)BN, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    z.tiles = 6 * C; z.trig = trig; z.alpha = alpha; z.dScale = dScale; z.pvOvf = pvOvf;
    static LF_TLS bool attrTl = false;
    if (!attrTl) { smemAttrNamed(contractPb8TailK<PAIR>, (size_t)TL_SMEM, "ctr4s::contractPb8TailK"); attrTl = true; }
    pdlLaunch(contractPb8TailK<PAIR>, dim3((unsigned)std::min(z.tiles, sms)), dim3(384), (size_t)TL_SMEM, z);
    return true;
  }
  if ((np == 400 || np == 416) && L > 384 && L <= 416) {
    ParamsPb8 q{};
    q.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, str16, { 64, (uint32_t)BM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, str16, { 64, (uint32_t)BN, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, p, dims, str8, { (uint32_t)BN, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    q.MT = (L + BM - 1) / BM; q.NT = (L + BN - 1) / BN; q.tiles = C * q.MT * q.NT; q.kt = (L + 63) / 64;
    q.trig = trig; q.alpha = alpha; q.dScale = dScale; q.pvOvf = pvOvf;
    if (lastKs == 1) {
      static LF_TLS bool attr400 = false;
      if (!attr400) { smemAttrNamed(contract4sPb8K<1, PAIR>, (size_t)SMEM_PB8, "ctr4s::contract4sPb8K<1>"); attr400 = true; }
      pdlLaunch(contract4sPb8K<1, PAIR>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM_PB8, q);
    } else {
      static LF_TLS bool attr416 = false;
      if (!attr416) { smemAttrNamed(contract4sPb8K<2, PAIR>, (size_t)SMEM_PB8, "ctr4s::contract4sPb8K<2>"); attr416 = true; }
      pdlLaunch(contract4sPb8K<2, PAIR>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM_PB8, q);
    }
    return true;
  }
  auto run = [&](auto width) {
    constexpr int bn = decltype(width)::value;
    ParamsPb8 q{};
    q.ma = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, dims, str16, { 64, (uint32_t)BM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.mb = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, y, dims, str16, { 64, (uint32_t)bn, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    q.mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, p, dims, str8, { (uint32_t)bn, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
    q.MT = (L + BM - 1) / BM; q.NT = (L + bn - 1) / bn; q.tiles = C * q.MT * q.NT; q.kt = (L + 63) / 64;
    q.trig = trig; q.alpha = alpha; q.dScale = dScale; q.pvOvf = pvOvf;
    if (lastKs == 1) launchPb8General<bn, 1, PAIR>(q, sms);
    else if (lastKs == 2) launchPb8General<bn, 2, PAIR>(q, sms);
    else if (lastKs == 3) launchPb8General<bn, 3, PAIR>(q, sms);
    else launchPb8General<bn, 4, PAIR>(q, sms);
  };
  // Four stages, paired stores. Preserve the 16 mod 32 byte row pitch.
  // Above two stock tiles, try two wider tiles first, then three narrower ones.
  if constexpr (PAIR == 2) {
    if (L > 2 * BN && L <= 2 * 240) { run(std::integral_constant<int, 240>{}); return true; }
    if (L > 2 * 240 && L <= 3 * 176) { run(std::integral_constant<int, 176>{}); return true; }
  }
  run(std::integral_constant<int, BN>{});
  return true;
}

inline bool contractPb8(int np, int L, size_t cs, int C, float alpha, const __nv_bfloat16* x, const __nv_bfloat16* y,
                        uint8_t* p, const float* dScale, unsigned* pvOvf, int trig = 0) {
  if (!pb8Applies(np, L) || C != 128) return false;
  // Read once per process. Set before the first call, including graph capture. Default 2 (#1138), 0 = rollback.
  static const int mode = [] {
    const char* v = getenv("AF3_TRI16_PB8_PAIR");
    if (!v) return 2;
    return (v[0] == '0' || v[0] == '1' || v[0] == '2') && !v[1] ? v[0] - '0' : 2;
  }();
  if (mode == 1) return contractPb8Impl<1>(np, L, cs, C, alpha, x, y, p, dScale, pvOvf, trig);
  if (mode == 2) return contractPb8Impl<2>(np, L, cs, C, alpha, x, y, p, dScale, pvOvf, trig);
  return contractPb8Impl<0>(np, L, cs, C, alpha, x, y, p, dScale, pvOvf, trig);
}
}  // namespace ctr4s
