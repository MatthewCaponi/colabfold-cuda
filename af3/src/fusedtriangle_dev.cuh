// fusedtriangle_dev.cuh - fusedtriangle's types, device helpers and the declarations of the kernels compiled apart (fusedtriangle_kernels.cuh). No host state, no __device__ variable.
#pragma once
#include "kern_dev.cuh"
#include "flash_dev.cuh"
// (PT: the pair's element. WITH_PT with the flag given - the trunk's pair outside its pair-track updates, t.p16; WITH_P16: a 16-bit pair known)
#define WITH_P16(...) do { if (zs::F16 && BF16_PAIR) { using PT = __nv_bfloat16; __VA_ARGS__; } else { using PT = zs::T; __VA_ARGS__; } } while (0)
#define WITH_PT(flag, ...) do { if (flag) WITH_P16(__VA_ARGS__); else { using PT = float; __VA_ARGS__; } } while (0)
template <class PT> __device__ __forceinline__ void pairSt(float* p, size_t i, float v) { reinterpret_cast<PT*>(p)[i] = fromF<PT>(v); }
#define WITH_PAIR_T(...) WITH_PT(PAIR16, __VA_ARGS__)
template <class PT> __device__ __forceinline__ float pairLd(const float* p, size_t i) {
  return (float)reinterpret_cast<const PT*>(p)[i];
}
__device__ __forceinline__ __nv_bfloat16 pairLdg(const __nv_bfloat16* p) { return __ldg(p); }
#if AF3_Z_F16
__device__ __forceinline__ zs::T pairLdg(const zs::T* p) { return zs::ldg(p); }
#endif
template <class PT> __device__ __forceinline__ float4 pairLd4(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) return *reinterpret_cast<const float4*>(p + i);
  else {
    uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(p) + i);
    float2 a = zs::unpack<PT>(&w.x), b = zs::unpack<PT>(&w.y);
    return make_float4(a.x, a.y, b.x, b.y);
  }
}
template <class PT> __device__ __forceinline__ void pairSt4(float* p, size_t i, float4 v) {
  if constexpr (std::is_same_v<PT, float>) *reinterpret_cast<float4*>(p + i) = v;
  else {
    const auto a = zs::pack<PT>(v.x, v.y), b = zs::pack<PT>(v.z, v.w);
    uint2 w; w.x = *reinterpret_cast<const uint32_t*>(&a); w.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(p) + i) = w;
  }
}
template <class PT> __device__ __forceinline__ float2 pairLd2(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) return *reinterpret_cast<const float2*>(p + i);
  else return zs::unpack<PT>(reinterpret_cast<const PT*>(p) + i);
}
template <class PT> __device__ __forceinline__ void pairSt2(float* p, size_t i, float2 v) {
  if constexpr (std::is_same_v<PT, float>) *reinterpret_cast<float2*>(p + i) = v;
  else *reinterpret_cast<typename zs::Pk<PT>::T2*>(reinterpret_cast<PT*>(p) + i) = zs::pack<PT>(v.x, v.y);
}
#ifndef LN_VEC16
#define LN_VEC16 1
#endif
#ifndef LN_VEC_MIN_K
#define LN_VEC_MIN_K 8
#endif
#ifndef LN_ROWS_IN_FLIGHT
#define LN_ROWS_IN_FLIGHT 8
#endif
template <int C, int R, int WARPS, class PT = float, bool FAST_VAR = false, int MAX_B = LN_ROWS_IN_FLIGHT, class RowOf>
__device__ __forceinline__ void lnRowsToShared(const float* __restrict__ x, RowOf rowOf, const float* __restrict__ scale,
                                               const float* __restrict__ offset, half* Xs, int LDX, int warp, int lane) {
  constexpr int RPW = R / WARPS, B = MAX_B > 0 && RPW % MAX_B == 0 ? MAX_B
                                  : (MAX_B >= 4 && RPW % 4 == 0) ? 4 : ((MAX_B >= 2 && RPW % 2 == 0) ? 2 : 1), K = C / 32;
#if LN_VEC16
  if constexpr (!std::is_same_v<PT, float> && K >= LN_VEC_MIN_K && K % 2 == 0 && MAX_B > 1) {
    // a bf16 row 4/8/16 bytes a lane (including C 384 -> K 12 -> VEC 4 uint2 loads/stores, where K % 8 == 0 left
    // OpenDDE's 384-channel triangleOutK and transitionUpK on 2-byte scalar loads): a lane's channels
    // (lane + 32 kk) * VEC .. + VEC-1, one load and one store each (opendde transitionUpK<384> 56.1 -> 45.0 ms,
    // triangleOutK<384> 39.2 -> 35.7 ms on 5CAJ)
    constexpr int VEC = K % 8 == 0 ? 8 : (K % 4 == 0 ? 4 : 2), KK = K / VEC;
    using VT = std::conditional_t<VEC == 8, uint4, std::conditional_t<VEC == 4, uint2, uint32_t>>;
    using FT = std::conditional_t<VEC >= 4, float4, float2>;
    float sc[K], of[K];
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      int ch = (lane + 32 * kk) * VEC;
      *reinterpret_cast<FT*>(sc + kk * VEC) = *reinterpret_cast<const FT*>(scale + ch);
      *reinterpret_cast<FT*>(of + kk * VEC) = *reinterpret_cast<const FT*>(offset + ch);
      if constexpr (VEC == 8) {
        *reinterpret_cast<FT*>(sc + kk * VEC + 4) = *reinterpret_cast<const FT*>(scale + ch + 4);
        *reinterpret_cast<FT*>(of + kk * VEC + 4) = *reinterpret_cast<const FT*>(offset + ch + 4);
      }
    }
    for (int base = 0; base < RPW; base += B) {
      VT w[B][KK];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        size_t row = rowOf(warp + (base + b) * WARPS);
#pragma unroll
        for (int kk = 0; kk < KK; ++kk)
          w[b][kk] = row != SIZE_MAX ? *reinterpret_cast<const VT*>(reinterpret_cast<const PT*>(x) + row * C + (lane + 32 * kk) * VEC)
                                     : VT{};
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        float v[K];
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          const PT* h = reinterpret_cast<const PT*>(&w[b][kk]);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e) { float2 f = ld2f(h + 2 * e); v[kk * VEC + 2 * e] = f.x; v[kk * VEC + 2 * e + 1] = f.y; }
        }
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) s += v[k];
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        float mean = s / C, inv;
        if constexpr (FAST_VAR) {
          float ss = 0.f;
#pragma unroll
          for (int k = 0; k < K; ++k) ss += v[k] * v[k];
          for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
          inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
        } else {
          float q = 0.f;
#pragma unroll
          for (int k = 0; k < K; ++k) { float d = v[k] - mean; q += d * d; }
          for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
          inv = rsqrtf(q / C + 1e-5f);
        }
        int r = warp + (base + b) * WARPS;
#pragma unroll
        for (int kk = 0; kk < KK; ++kk) {
          VT o4; half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e)
            oh[e] = __floats2half2_rn((v[kk * VEC + 2 * e] - mean) * inv * sc[kk * VEC + 2 * e] + of[kk * VEC + 2 * e],
                                      (v[kk * VEC + 2 * e + 1] - mean) * inv * sc[kk * VEC + 2 * e + 1] + of[kk * VEC + 2 * e + 1]);
          *reinterpret_cast<VT*>(Xs + r * LDX + (lane + 32 * kk) * VEC) = o4;
        }
      }
    }
    return;
  } else {
#else
  {
#endif
  float sc[MAX_B > 1 ? K : 1], of[MAX_B > 1 ? K : 1]; // a lane's channels' scale and offset, loaded once for all its rows
  if constexpr (MAX_B > 1) {
#pragma unroll
    for (int k = 0; k < K; ++k) { sc[k] = scale[lane + 32 * k]; of[k] = offset[lane + 32 * k]; }
  }
  for (int base = 0; base < RPW; base += B) {
    PT w[B][K];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      size_t row = rowOf(warp + (base + b) * WARPS);
      const PT* xp = reinterpret_cast<const PT*>(x) + (row != SIZE_MAX ? row * C + lane : 0);
#pragma unroll
      for (int k = 0; k < K; ++k) w[b][k] = row != SIZE_MAX ? xp[32 * k] : zs::zero<PT>();
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = (float)w[b][k]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, inv;
      if constexpr (FAST_VAR) {
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) ss += v[k] * v[k];
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
        inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
      } else {
        float q = 0.f;
#pragma unroll
        for (int k = 0; k < K; ++k) { float d = v[k] - mean; q += d * d; }
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
        inv = rsqrtf(q / C + 1e-5f);
      }
      half* xrow = Xs + (warp + (base + b) * WARPS) * LDX + lane;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        float sk = MAX_B > 1 ? sc[k] : scale[lane + 32 * k];
        float ok = MAX_B > 1 ? of[k] : offset[lane + 32 * k];
        xrow[32 * k] = __float2half((v[k] - mean) * inv * sk + ok);
      }
    }
  }
  }
}
__global__ void tileColumnsK(const half* __restrict__ W, int K, int ld, int col0, int cols, int NC, half* __restrict__ out);
// A weight stage of NC = 16 or 32 halves a row, unpadded, its 16-byte chunks XOR-swizzled so both the
// cp.async writes (a warp's 512 contiguous bytes) and the ldmatrix.trans reads (8 consecutive rows at one
// chunk) are conflict-free - padded rows kept the reads clean and serialised the writes
template <int NC>
__device__ __forceinline__ int stageSw(int k, int c) {
  static_assert(NC == 16 || NC == 32, "a 32- or 64-byte stage row");
  if constexpr (NC == 16) return k * NC + (c ^ (((k >> 2) & 1) << 3));
  else return k * NC + (c ^ (((k >> 1) & 3) << 3));
}

// triIn256K's weights as it streams them (5 C^2 halves, NC columns a tile): the
// projection's first half (a and b), its second (their gates), then the gating linear - so step j's
// tile is at (j * C) * NC whichever of the three it falls in, the second half 2 C^2 on
constexpr size_t triInTileHalves(int C) { return (size_t)5 * C * C; }
__global__ void tileTriInK(const half* __restrict__ Wpg, const half* __restrict__ Wg, int C, int NC, half* __restrict__ out);
__global__ void tileTriIn3K(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wg,
 int C, int NC, half* __restrict__ out);

constexpr int TI_NC = 32;
// a stage's two [C][TI_NC] weight chunks, unpadded 64-byte rows with each 16-byte piece XOR-swizzled by
// (k >> 1) & 3 (tiSw): eight cp.async writes then fill one aligned 128-byte line and the 8-row ldmatrix
// reads still hit distinct banks (the padded 80-byte rows: ncu, 31% of triInK's shared wavefronts excessive).
// 55.3 -> 53.2 ms of a 261-token fold, 725 -> 698 at 1,044, byte-identical. (gridInK's 144-byte rows the
// same way, 128 bytes with k & 7: no change, so left.)
__host__ __device__ constexpr size_t tiStage(int C) { return (size_t)2 * C * TI_NC * 2; }
__device__ __forceinline__ int tiSw(int k, int c) { return stageSw<TI_NC>(k, c); }
template <int C, int WARPS, class TA, bool BIAS = false, class PT = float>
__global__ void __launch_bounds__(WARPS * 32) triInK(const float* __restrict__ pair, const float* __restrict__ mask,
 const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const half* __restrict__ Wpg,
 const half* __restrict__ Wg, TA* __restrict__ a, TA* __restrict__ b, half* __restrict__ t2, int n, int np,
 size_t cs, const float* __restrict__ bias = nullptr);
template <int C, int WARPS, class TP, bool BIAS = false, class PT = float>
__global__ void __launch_bounds__(WARPS * 32) triOutK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
 const float* __restrict__ cnOffset, const half* __restrict__ Wout, const half* __restrict__ t2,
 float* __restrict__ pair, int n, int np, size_t cs, const float* __restrict__ bias = nullptr);
template <int C, int WARPS, class TP, bool BIAS = false, class PT = float>
__global__ void __launch_bounds__(WARPS * 32) triOutPK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
 const float* __restrict__ cnOffset, const half* __restrict__ Wout, const half* __restrict__ t2,
 float* __restrict__ pair, int n, int np, size_t cs, const float* __restrict__ bias = nullptr);

// triOutK for a SMALL pair, in warp sets (triInSK's reason, fused256.cuh): a block is RW row tiles of 16 and SETS sets
// of RW warps - the product tile centre-normed once by all of them, then set k makes output columns k C / SETS .. and
// their epilogue (gate, bias, residual) alone, a warp's chain of MMAs 1 / SETS as long. One tile a block (C 128, biased).
template <int C, int RW, int SETS, class TP> constexpr size_t triOutSSmem() {
  return (size_t)C * (C + 8) * 2 + (size_t)16 * RW * (C + 8) * 2 + (size_t)C * (16 * RW + 16 / sizeof(TP)) * sizeof(TP)
         + (size_t)2 * C * 4 + (size_t)RW * SETS * 16 * (C / SETS + 4) * 4;
}
template <int C, int RW, int SETS, class TP, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1) triOutSK(const TP* __restrict__ prod, const float* __restrict__ cnScale,
 const float* __restrict__ cnOffset, const half* __restrict__ Wout, const half* __restrict__ t2,
 float* __restrict__ pair, int n, int np, size_t cs, const float* __restrict__ bias);
constexpr int TI_WARPS = 8, TO_WARPS = 8;    // triInK: 8 warps fit two blocks an SM (1044 tokens: 828 -> 748 ms against 16)
// rows a block, by size: a small input in the large tiles left most of the device idle (68 tokens:
// 36 blocks of 256 rows on 108 SMs); the warps are the largest that still give two blocks an SM
constexpr size_t MIN_BLOCKS = 54;      // swept: 68 tokens 89.3 -> 75.8 ms of trunk at 54, 150 tokens flat (108 and 216 slower there)
template <class TP> constexpr size_t triOutPSmem(int warps = TO_WARPS) {
  return (size_t)128 * 136 * 2 + (size_t)16 * warps * 136 * 2 + (size_t)2 * 128 * (16 * warps + 16 / sizeof(TP)) * sizeof(TP)
         + 2 * 128 * sizeof(float);
}
template <class TP> constexpr size_t triOutSmem(int warps = TO_WARPS) {
  return (size_t)128 * 136 * 2 + (size_t)16 * warps * 136 * 2 + (size_t)128 * (16 * warps + 16 / sizeof(TP)) * sizeof(TP);
}
template <int C, int N, int WARPS, class PT = float>
__global__ void __launch_bounds__(WARPS * 32, C <= 128 ? 4 : 3) lnHeadsK(const float* __restrict__ x, const float* __restrict__ lnScale,
 const float* __restrict__ lnOffset, const half* __restrict__ Wp, float* __restrict__ out, size_t rows,
 half* __restrict__ biasOut = nullptr, int L = 0, int H = 0, int stride = 0, bool tr = false, size_t r0 = 0,
 const float* __restrict__ pairMask = nullptr, const float* __restrict__ rowBias = nullptr);

// The grid attention's input projection: LN(pair row) -> q, k, v, gate (C x NQ), for output rows
// q0 .. q0+rows of the attention's (row, position) order; in the column direction (tr) output row
// (r, j) reads pair row (j, r), so the transposed copy the unfused form made is never written.
// With `bias` (only when one call covers every row), it also writes the pair bias - LN(pair) times
// the (C, 16) zero-padded bias projection, heads < 16 - straight into the flash kernel's
// [h][i][stride] f16 layout, scaled by log2(e), (i, j) swapped where `swap`.
// a key's place in flash8's transposed V (fp8VtK's order within each 64-key group)
__host__ __device__ inline int vtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}
// gridInK's dynamic shared memory (its launchers', and its own __launch_bounds__')
constexpr size_t gridInSmem(int warps, int nc = 64, int C = 128) {
  size_t xr = (size_t)16 * warps * (C + 8) * 2, st = (size_t)C * (nc + 8) * 2, ys = (size_t)16 * warps * (nc + 8) * 2;
  return st + (xr > st + ys ? xr : st + ys);
}
template <int C, int NQ, int WARPS, class PT = float, int NCI = 64, int MT = 1,
 int MINB = (WARPS == 4 && NCI == 64 && MT == 1 && (C == 128 || C == 64)) ? 3
 : (((WARPS == 8 && NCI == 64 && MT == 1) || (WARPS == 4 && NCI == 32 && MT == 2)) && (C == 128 || C == 64)) ? 2 : 1>
__global__ void __launch_bounds__(WARPS * 32, fitBlocks(MINB, gridInSmem(WARPS, NCI, C))) gridInK(const float* __restrict__ pair, const float* __restrict__ lnScale,
 const float* __restrict__ lnOffset, const half* __restrict__ Wq, half* __restrict__ out, int n, size_t q0,
 size_t rows, bool tr, const half* __restrict__ Wb, half* __restrict__ bias, int heads, int stride, bool swap,
 const float* __restrict__ qb = nullptr,
 uint8_t* __restrict__ kv8 = nullptr,
 uint8_t* __restrict__ vt8 = nullptr,
 size_t wlo = 0, size_t whi = SIZE_MAX);
template <int C, int WD, int WARPS, class PT = float, int WQ = 1,
          int MINB = (C == 128 && WD == 128 && WARPS == 4 && WQ == 1) ? (LF_ACC16 && !std::is_same_v<PT, float> ? 4 : 3) : (C <= 128 && WARPS == 4 && WQ == 4) ? 2 : 1>
#if LF_REG_STAGES
__global__ void __launch_bounds__(WARPS * 32, (C <= 128 && WARPS == 4 && WQ == 4) ? 2 : 1)
#else
__global__ void __launch_bounds__(WARPS * 32, MINB)
#endif
gridOutK(const half* __restrict__ gathered, const half* __restrict__ Wout,
    float* __restrict__ pair, int n, size_t q0, size_t rows, bool tr, const float* __restrict__ ob = nullptr)
;
template <int C, int WARPS, class PT, int XST, int MINB>
__global__ void __launch_bounds__(WARPS * 32, MINB)
gridOutPK(const half* __restrict__ gathered, const half* __restrict__ Wout,
 float* __restrict__ pair, int n, size_t q0, size_t rows, bool tr, const float* __restrict__ ob);
// gridInK for a SMALL pair, in warp sets (as triInSK, fused256.cuh: the card idle, a call one warp's chain): a block is
// RW row tiles of 16 and SETS sets of RW warps - the rows LayerNorm'd once by all of them, then set k takes the weight's
// 32-column chunks k, k + SETS, ... through stages of its own; set 0 then makes the pair bias. The whole grid in one
// call, f16 outputs, the bias in the (i, j) order of the rows read (swap == tr), heads <= 8.
template <int C, int NQ, int RW, int SETS> __host__ __device__ constexpr size_t gridInSTail() { return (size_t)RW * SETS * 16 * (32 + 8) * 2; }
template <int C, int NQ, int RW, int SETS> constexpr size_t gridInSSmem() {
  const size_t rows = (size_t)16 * RW * (C + 8) * 2, tail = gridInSTail<C, NQ, RW, SETS>();
  return rows + (size_t)SETS * 2 * C * 32 * 2 + (tail <= rows ? 0 : tail);
}
template <int C, int NQ, int RW, int SETS, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
gridInSK(const float* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
 const half* __restrict__ Wq, half* __restrict__ out, int n, size_t rows, bool tr, const half* __restrict__ Wb,
 half* __restrict__ bias, int heads, int stride, const float* __restrict__ qb, bool swap);
// gridOutK for a SMALL pair in two warp sets (triOutSK's form): the gathered rows staged once, set k the output columns
// k C / 2 .. and their residual. One 64-row tile a block.
template <int C, int RW, int SETS> constexpr size_t gridOutSSmem() {
  return (size_t)C * (C + 8) * 2 + (size_t)16 * RW * (C + 8) * 2 + (size_t)RW * SETS * 16 * (C / SETS + 4) * 4;
}
template <int C, int RW, int SETS, class PT>
__global__ void __launch_bounds__(RW * SETS * 32, 1)
gridOutSK(const half* __restrict__ gathered, const half* __restrict__ Wout, float* __restrict__ pair, int n, size_t rows,
 bool tr, const float* __restrict__ ob);
#ifndef GI_T4_NC
#define GI_T4_NC 32
#endif
#ifndef GO_QUARTERS
#define GO_QUARTERS 1
#endif
constexpr int GI_WARPS = 8, GO_WARPS = 8;
