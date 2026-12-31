// triingemm_kernels.cuh - kernel bodies: lnPlaneK triInGemmK triInGemmPackK. Only their own unit includes this file.
#pragma once
#include "triingemm_dev.cuh"
// The triangle multiplication's input side as a tiled GEMM (Ampere on): LN(pair) -> [projection | gate] and the
// gating linear, the gated, masked a and b written channel-major and the gating linear's raw output t2 - what
// triIn256K computes, with the opposite trade. triIn256K keeps a warp's 16 LN'd rows in registers as A fragments
// and streams the weights 16 columns a step, so each weight fragment it loads from shared memory feeds one warp's
// 16 rows (Nsight Compute at 384 channels: shared memory 70% busy, the tensor pipe ~50%, 172 registers, two blocks
// an SM). Here the LN'd rows are written once as f16 (lnPlaneK, the padded plane's rows) and a block of 4 warps
// computes a 128 x 128 tile from them, each warp 64 x 64 - 32 MMA chains and 4 MMAs for every ldmatrix - with A and
// B both streamed through a three-stage cp.async pipeline. The grid runs a row tile's column tiles side by side, so
// its A rows are read from L2 after the first.
//
// The weights are packed once (triInGemmWeights) into [NT][C][128] tiles: for the first C/32 tiles,
// [proj 32 | gate 32 | proj 32 | gate 32] - each warp's 64 columns are 32 projection columns and their gates, so
// the gating happens in registers - then C/128 tiles of the gating linear. A projection column 2ch is a's channel
// ch, 2ch + 1 b's (the [projection | gate] matrix's interleave, as triIn256K reads it).

// LN of the padded plane's rows into f16 (a padding row is LN(0) = the offset, as triIn256K computes it);
// TR: read pair transposed (row (i, j) takes pair (j, i), for the incoming FP8/TN triangle contraction);
// 8/16-byte vectorised loads and stores for K % 4 == 0 (C 384/512 in bf16 or float: opendde lnPlaneK<384> 9.3 -> 7.7 ms,
// intellifold2 lnPlaneK<512> 43.7 -> 41.4 ms on 5CAJ)
// E8 (C a multiple of 128): the plane written e4m3 at x16, a byte an element - tinw90's operand, with no f16 plane between
template <int C, class PT, bool TR, bool E8>
__global__ void __launch_bounds__(256, 6)
lnPlaneK(const float* __restrict__ pair, half* __restrict__ out, int n, int np, const float* __restrict__ sc,
         const float* __restrict__ of) {
  constexpr int K = C / 32;
  size_t q = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5), pp = (size_t)np * np;
  int lane = threadIdx.x & 31;
  if (q >= pp) return;
  unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
  bool real = i < (unsigned)n && j < (unsigned)n;
  size_t pr = TR ? ((size_t)j * n + i) : ((size_t)i * n + j);
  if constexpr (K % 4 == 0) {
    constexpr int VEC = (!std::is_same_v<PT, float> && K % 8 == 0) ? 8 : 4, KK = K / VEC;
    using InVT = std::conditional_t<std::is_same_v<PT, float>, float4, std::conditional_t<VEC == 8, uint4, uint2>>;
    using OutVT = std::conditional_t<VEC == 8, uint4, uint2>;
    float v[K], s = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        InVT w = *reinterpret_cast<const InVT*>(xp + (lane + 32 * kk) * VEC);
        if constexpr (std::is_same_v<PT, float>) {
          v[kk * 4 + 0] = w.x; v[kk * 4 + 1] = w.y; v[kk * 4 + 2] = w.z; v[kk * 4 + 3] = w.w;
          s += w.x + w.y + w.z + w.w;
        } else {
          const PT* h = reinterpret_cast<const PT*>(&w);
#pragma unroll
          for (int e = 0; e < VEC / 2; ++e) {
            float2 f = ld2f(h + 2 * e);
            v[kk * VEC + 2 * e] = f.x; v[kk * VEC + 2 * e + 1] = f.y;
            s += f.x + f.y;
          }
        }
      }
    } else {
#pragma unroll
      for (int k = 0; k < K; ++k) v[k] = 0.f;
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C, qd = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) { float d = v[k] - mean; qd += d * d; }
    for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
    float inv = rsqrtf(qd / C + 1e-5f);
    half* yp = out + q * C;
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      int ch = (lane + 32 * kk) * VEC;
      OutVT o4; half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
      for (int e = 0; e < VEC / 4; ++e) {
        float4 sc4 = __ldg(reinterpret_cast<const float4*>(sc + ch + 4 * e));
        float4 of4 = __ldg(reinterpret_cast<const float4*>(of + ch + 4 * e));
        int b = kk * VEC + 4 * e;
        if constexpr (E8) {
          const __nv_fp8x2_e4m3 q0(make_float2(((v[b] - mean) * inv * sc4.x + of4.x) * 16.f, ((v[b + 1] - mean) * inv * sc4.y + of4.y) * 16.f));
          const __nv_fp8x2_e4m3 q1(make_float2(((v[b + 2] - mean) * inv * sc4.z + of4.z) * 16.f, ((v[b + 3] - mean) * inv * sc4.w + of4.w) * 16.f));
          reinterpret_cast<uint32_t*>(&o4)[e] = (uint32_t)(*reinterpret_cast<const uint16_t*>(&q0)) | ((uint32_t)(*reinterpret_cast<const uint16_t*>(&q1)) << 16);
        } else {
        oh[2 * e]     = __floats2half2_rn((v[b] - mean) * inv * sc4.x + of4.x, (v[b + 1] - mean) * inv * sc4.y + of4.y);
        oh[2 * e + 1] = __floats2half2_rn((v[b + 2] - mean) * inv * sc4.z + of4.z, (v[b + 3] - mean) * inv * sc4.w + of4.w);
        }
      }
      if constexpr (E8) {
        if constexpr (VEC == 8) *reinterpret_cast<uint2*>(reinterpret_cast<uint8_t*>(out) + q * C + ch) = make_uint2(reinterpret_cast<uint32_t*>(&o4)[0], reinterpret_cast<uint32_t*>(&o4)[1]);
        else *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out) + q * C + ch) = reinterpret_cast<uint32_t*>(&o4)[0];
      } else
      *reinterpret_cast<OutVT*>(yp + ch) = o4;
    }
    return;
  }
  float v[K], s = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { v[k] = real ? pairLd<PT>(pair, pr * C + lane + 32 * k) : 0.f; s += v[k]; }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, qd = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { float d = v[k] - mean; qd += d * d; }
  for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
  float inv = rsqrtf(qd / C + 1e-5f);
#pragma unroll
  for (int k = 0; k < K; ++k) out[q * C + lane + 32 * k] = __float2half((v[k] - mean) * inv * sc[lane + 32 * k] + of[lane + 32 * k]);
}
template <int C, class TA, bool TR>
__global__ void __launch_bounds__(128) triInGemmK(const half* __restrict__ X, const float* __restrict__ pair,
    const float* __restrict__ mask, const half* __restrict__ Wg, TA* __restrict__ a, TA* __restrict__ b,
    half* __restrict__ t2, int n, int np, size_t cs) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
  if constexpr (sizeof(TA) == 1) return;
#endif
  constexpr int KC = C / 32, NAB = C / 32, NT = NAB + (C + 127) / 128, LDT = sizeof(TA) == 1 ? 80 : 72;
  extern __shared__ __align__(16) unsigned char smem[];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  int wm = warp & 1, wn = warp >> 1;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);   // the column tile (fastest: a row tile's run together)
  const size_t pp = (size_t)np * np, row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  const half* Wt = Wg + (size_t)t * C * 128;
  // the thread's eight rows' masks, read before the main loop (issued under the pipeline's fill)
  float msk[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t q = row0 + wm * 64 + mi * 16 + g + h * 8;
      float v = 0.f;
      if (t < NAB && q < pp) {
        unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
        if (i < (unsigned)n && j < (unsigned)n) v = mask ? mask[TR ? ((size_t)j * n + i) : ((size_t)i * n + j)] : 1.f;
      }
      msk[mi][h] = v;
    }
  float acc[4][8][4] = {};
  tgMain<C>(X, Wt, row0, pp, smem, acc);
  __syncthreads();                      // the stages are free: the epilogue's staging takes them
  if (t < NAB) {
    // a and b: projection n8 tiles 0..3 against their gates 4..7, staged channel-major for 8/16-byte row stores
    TA* Ta = (TA*)smem + warp * 2 * 16 * LDT;
    TA* Tb = Ta + 16 * LDT;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g;
      const float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        const float* p = acc[mi][j]; const float* q = acc[mi][j + 4];
        Ta[chl * LDT + r0] = TA(p[0] * sigmH(q[0]) * m0);
        Tb[chl * LDT + r0] = TA(p[1] * sigmH(q[1]) * m0);
        Ta[chl * LDT + r0 + 8] = TA(p[2] * sigmH(q[2]) * m1);
        Tb[chl * LDT + r0 + 8] = TA(p[3] * sigmH(q[3]) * m1);
      }
    }
    __syncwarp();
    if constexpr (sizeof(TA) == 1) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int idx = lane + 32 * i, chl = idx >> 2, r16 = (idx & 3) * 16;
        size_t q = row0 + wm * 64 + r16;
        if (q < cs) {
          size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r16);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r16);
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int idx = lane + 32 * i, chl = idx >> 3, r8 = (idx & 7) * 8;
        size_t q = row0 + wm * 64 + r8;
        if (q < cs) {
          size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r8);
        }
      }
    }
  } else {
    auto t2At = [&](size_t q) -> size_t {
      if constexpr (!TR) return q;
      unsigned u = (unsigned)q, iq = u / (unsigned)np;
      return (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
    };
    int c0 = (t - NAB) * 128 + wn * 64 + 2 * tig;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      size_t q0 = row0 + wm * 64 + mi * 16 + g, q1 = q0 + 8;
      size_t r0 = t2At(q0), r1 = t2At(q1);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (c0 + j * 8 >= C) continue;      // (a width not a multiple of 128 - Mol-1's 448 and 320: the last tile's padding)
        if (q0 < pp) *reinterpret_cast<half2*>(t2 + r0 * C + c0 + j * 8) = __floats2half2_rn(acc[mi][j][0], acc[mi][j][1]);
        if (q1 < pp) *reinterpret_cast<half2*>(t2 + r1 * C + c0 + j * 8) = __floats2half2_rn(acc[mi][j][2], acc[mi][j][3]);
      }
    }
  }
}

// [NT][C][128] tiles from the [C][2C] projection and gate matrices and the [C][C] gating linear (see above)
__global__ void triInGemmPackK(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wgl,
                               int C, half* __restrict__ out, bool direct) {
  size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int NAB = C / 32, NT = NAB + (C + 127) / 128;
  if (e >= (size_t)NT * C * 128) return;
  int cl = (int)(e % 128); size_t rest = e / 128; int k = (int)(rest % C), t = (int)(rest / C);
  // Hopper TMA reads K contiguously. Rearrange the final gate so
  // each lane can store eight consecutive halves in a single vector.
  size_t dst = e;
  if (direct) {
    dst = ((size_t)t * 128 + cl) * C + k;
    if (t >= NAB) cl = (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
  }
  half v;
  if (t < NAB) {
    int seg = cl >> 5, i = cl & 31;
    int p = t * 64 + (seg >> 1) * 32 + i;                         // the projection column (seg 0, 2) or its gate's (1, 3)
    v = (seg & 1 ? Wgate : Wp)[(size_t)k * 2 * C + p];
  } else {
    const int col = (t - NAB) * 128 + cl;
    v = col < C ? Wgl[(size_t)k * C + col] : __float2half(0.f);
  }
  out[dst] = v;
}
