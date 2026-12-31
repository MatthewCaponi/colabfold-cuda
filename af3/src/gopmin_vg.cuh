// Optional device prototype for C388. Include after gopmin.cuh.
// Same Lcg8 and Rt8 as inK8TiledTrans<true>, plus the final 8x8 V and gate
// from msa8::vgToHeadsK. Valid only for a whole, unchanged S.
// Launch 128 threads on (nPad8 / 4, Sp / 128) with opt-in dynamic shared memory.
// nPad8 = round_up(n, 8), Sp = round_up(S, 128). All arguments are required.
#pragma once
namespace gopm {
static_assert(R == 64);
constexpr size_t SMEM_DUAL_VG = SMEM8_TILED<64, 32, false> + 2 * 64 * sizeof(float)
                               + R * 144 + 2 * 64 * 128;
static_assert(SMEM_DUAL_VG == 56320);

__global__ void __launch_bounds__(128, 4)
dualVG(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO,
       const half* __restrict__ wl, const half* __restrict__ wr, const float* __restrict__ mask,
       uint8_t* __restrict__ Lcg8, uint8_t* __restrict__ Rt8,
       int S, int Sp, int n, int nPad8, float scaleL, float scaleR,
       const half* __restrict__ Wv, const half* __restrict__ Wg,
       half* __restrict__ vh, half* __restrict__ gate,
       const float* __restrict__ lnS1, const float* __restrict__ lnO1) {
  constexpr int CM8 = 64, O = 32, BT = 4, RS = 128, NC = 2 * O, LDA8 = CM8 * 2 + 16, LDB = NC * 2 + 16, TSTR = RS + 16;
  const int tok0 = (int)blockIdx.x * BT, s0 = (int)blockIdx.y * RS;
  const int ntok = min(BT, nPad8 - tok0);
  if (ntok <= 0 || s0 >= Sp) return;

  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* Bs = sm;
  unsigned char* As = Bs + (size_t)CM8 * LDB;
  uint8_t* sT = As + (size_t)R * LDA8;
  float* sMask = reinterpret_cast<float*>(sT + (size_t)2 * O * TSTR);
  float* sLnS = sMask + RS * BT;
  float* sLnO = sLnS + CM8;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  const int sa = warp * 16 + g, sb_row = sa + 8;

#pragma unroll
  for (int p = tid; p < CM8 * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q & (O / 8 - 1)) * 8, true);
  }
  if (tid < CM8) { sLnS[tid] = lnS[tid]; sLnO[tid] = lnO[tid]; }
  if (tid < CM8) { sLnO[CM8 + tid] = lnS1[tid]; sLnO[2 * CM8 + tid] = lnO1[tid]; }
  // Store the attention LN in a second tile. XOR each weight row in 16-byte
  // units so both matrices fit without padding. Undo the same XOR at ldmatrix.
  unsigned char* A1 = reinterpret_cast<unsigned char*>(sLnO + 3 * CM8);
  unsigned char* Bv = A1 + R * LDA8;
  unsigned char* Bg = Bv + CM8 * 128;
  auto wix = [](int k, int q) { return k * 128 + (q ^ (k & 7)) * 16; };
#pragma unroll
  for (int p = tid; p < 512; p += 128) {
    const int k = p >> 3, q = p & 7;
    cpAsync16(Bv + wix(k, q), Wv + p * 8, true);
    cpAsync16(Bg + wix(k, q), Wg + p * 8, true);
  }
  PDL_WAIT();
  cpCommit();
#pragma unroll
  for (int r0 = 0; r0 < RS; r0 += 32) {
    const int r = r0 + (tid >> 2), t = tid & 3;
    const int s = s0 + r, tok = tok0 + t;
    sMask[r * BT + t] = (s < S && tok < n) ? __ldg(mask + (size_t)s * n + tok) : 0.f;
  }
  cpWait<0>();
  __syncthreads();

  auto q8 = [](float v) -> uint8_t { __nv_fp8_e4m3 e(v); return *reinterpret_cast<const uint8_t*>(&e); };
  const int colBase = tid >> 3, seg = (tid & 7) * 16;
  const int nIter = ntok * 2;
  float4 xpre[8];
  auto prefetchX = [&](int it2) {
    const int tk = tok0 + (it2 >> 1);
    const bool tokOk = tk < n;
    const int sbase = s0 + (it2 & 1) * R + (tid >> 4), c4 = tid & 15;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int s = sbase + b * 8;
      xpre[b] = (tokOk && s < S) ? __ldg(reinterpret_cast<const float4*>(msa + ((size_t)s * n + tk) * CM8) + c4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
  };
  prefetchX(0);

  for (int it = 0; it < nIter; ++it) {
    const int t = it >> 1, h = it & 1, tok = tok0 + t, sb = s0 + h * R;
    if (tok >= n) {
      // The batched GEMM reads padded V columns, but gate has no such columns.
#pragma unroll
      for (int p = tid; p < 512; p += 128) {
        const int head = p >> 6, row = sb + (p & 63);
        if (row < S)
          *reinterpret_cast<uint4*>(vh + (((size_t)head * nPad8 + tok) * S + row) * 8) = make_uint4(0, 0, 0, 0);
      }
      if (it + 1 < nIter) prefetchX(it + 1);
      if (h == 1) {
        if (it + 1 == nIter) PDL_TRIGGER();
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int col = colBase; col < O; col += 16) {
          const int cg = col >> 3, cl = col & 7;
          const size_t rowL = (size_t)cg * ((size_t)nPad8 * 8) + (size_t)(tok >> 3) * 64 + (size_t)cl * 8 + (tok & 7);
          *reinterpret_cast<uint4*>(Lcg8 + rowL * Sp + s0 + seg) = z4;
        }
      }
      continue;
    }
    float4 xv[8];
#pragma unroll
    for (int b = 0; b < 8; ++b) xv[b] = xpre[b];
    if (it + 1 < nIter) prefetchX(it + 1);
    const int l16 = tid & 15, c0 = l16 * 4;
    const float4 g0 = *reinterpret_cast<const float4*>(sLnS + c0), b0 = *reinterpret_cast<const float4*>(sLnO + c0);
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int lr = b * 8 + (tid >> 4), s = sb + lr;
      const bool ok = s < S;
      const float4 v = xv[b];
      float sm1 = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int off = 8; off; off >>= 1) sm1 += __shfl_xor_sync(~0u, sm1, off);
      const float mean = sm1 * (1.f / (float)CM8);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float ss = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
#pragma unroll
      for (int off = 8; off; off >>= 1) ss += __shfl_xor_sync(~0u, ss, off);
      const float inv = ok ? rsqrtf(ss * (1.f / (float)CM8) + 1e-5f) : 0.f;
      const float n0 = d0 * inv, n1 = d1 * inv, n2 = d2 * inv, n3 = d3 * inv;
      union { half2 h2[2]; uint2 u2; } p0;
      p0.h2[0] = __floats2half2_rn(ok ? fmaf(n0, g0.x, b0.x) : 0.f, ok ? fmaf(n1, g0.y, b0.y) : 0.f);
      p0.h2[1] = __floats2half2_rn(ok ? fmaf(n2, g0.z, b0.z) : 0.f, ok ? fmaf(n3, g0.w, b0.w) : 0.f);
      *reinterpret_cast<uint2*>(As + lr * LDA8 + c0 * 2) = p0.u2;
      {
        if (ok) {
          const float4 g1 = *reinterpret_cast<const float4*>(sLnO + CM8 + c0), b1 = *reinterpret_cast<const float4*>(sLnO + 2 * CM8 + c0);
          union { half2 h2[2]; uint2 u2; } p1;
          p1.h2[0] = __floats2half2_rn(fmaf(n0, g1.x, b1.x), fmaf(n1, g1.y, b1.y));
          p1.h2[1] = __floats2half2_rn(fmaf(n2, g1.z, b1.z), fmaf(n3, g1.w, b1.w));
          *reinterpret_cast<uint2*>(A1 + lr * LDA8 + c0 * 2) = p1.u2;
        } else {
          *reinterpret_cast<uint2*>(A1 + lr * LDA8 + c0 * 2) = make_uint2(0, 0);
        }
      }
    }
    __syncthreads();

    float acc[NC / 8][4];
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < CM8 / 16; ++ks) {
      uint32_t a[4];
      ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA8 + ks * 32 + (lane >> 4) * 16);
#pragma unroll
      for (int nt = 0; nt < NC / 8; nt += 2) {
        uint32_t vb[4];
        ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
        mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
      }
    }

    const int rowOff = h * R;
    const float maL = sMask[(rowOff + sa) * BT + t] * scaleL, mbL = sMask[(rowOff + sb_row) * BT + t] * scaleL;
    const float maR = sMask[(rowOff + sa) * BT + t] * scaleR, mbR = sMask[(rowOff + sb_row) * BT + t] * scaleR;
#pragma unroll
    for (int nt = 0; nt < NC / 8; ++nt) {
      const int c = nt * 8 + tig * 2;
      const int side = c >= O ? 1 : 0, cc = c & (O - 1);
      const float ma = side ? maR : maL, mb = side ? mbR : mbL;
      uint8_t* base = sT + (side * O + cc) * TSTR + rowOff;
      base[sa]            = q8(acc[nt][0] * ma);
      base[TSTR + sa]     = q8(acc[nt][1] * ma);
      base[sb_row]        = q8(acc[nt][2] * mb);
      base[TSTR + sb_row] = q8(acc[nt][3] * mb);
    }

    // The first half of sT must survive until the second half completes.
    // All warps have finished reading As at the barrier. Reuse it for V,
    // then gate. Finish all reads before the next iteration writes As.
    __syncthreads();
    {
      const int rowBase = sb;
      auto* sOut = As;
      // 1) v = ln @ Wv -> vh[head][tok][rowBase..rowBase+63][0..7]
      float vgAcc[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { vgAcc[nt][0] = 0.f; vgAcc[nt][1] = 0.f; vgAcc[nt][2] = 0.f; vgAcc[nt][3] = 0.f; }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a[4];
        ldsm4(a, A1 + (warp * 16 + (lane & 15)) * LDA8 + ks * 32 + (lane >> 4) * 16);
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t vb[4];
          ldsm4t(vb, Bv + wix(ks * 16 + kl, nt + cl / 8));
          mma16816(vgAcc[nt], a, vb[0], vb[1]); mma16816(vgAcc[nt + 1], a, vb[2], vb[3]);
        }
      }
      // The 8,192-byte V transpose fits in the 9,216-byte As tile.
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<half2*>(sOut + (nt * R + sa) * 16 + tig * 4) = __floats2half2_rn(vgAcc[nt][0], vgAcc[nt][1]);
        *reinterpret_cast<half2*>(sOut + (nt * R + sb_row) * 16 + tig * 4) = __floats2half2_rn(vgAcc[nt][2], vgAcc[nt][3]);
      }
      __syncthreads();
#pragma unroll
      for (int p = tid; p < 8 * R; p += 128) {
        const int head = p >> 6, r = p & 63;
        if (rowBase + r < S)
          *reinterpret_cast<uint4*>(vh + (((size_t)head * nPad8 + tok) * S + (rowBase + r)) * 8) =
              *reinterpret_cast<const uint4*>(sOut + p * 16);
      }
      __syncthreads();

      // 2) gate = ln @ Wg -> gate[rowBase..rowBase+63][tok][0..63]
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { vgAcc[nt][0] = 0.f; vgAcc[nt][1] = 0.f; vgAcc[nt][2] = 0.f; vgAcc[nt][3] = 0.f; }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a[4];
        ldsm4(a, A1 + (warp * 16 + (lane & 15)) * LDA8 + ks * 32 + (lane >> 4) * 16);
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t vb[4];
          ldsm4t(vb, Bg + wix(ks * 16 + kl, nt + cl / 8));
          mma16816(vgAcc[nt], a, vb[0], vb[1]); mma16816(vgAcc[nt + 1], a, vb[2], vb[3]);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<half2*>(sOut + sa * LDA8 + nt * 16 + tig * 4) = __floats2half2_rn(vgAcc[nt][0], vgAcc[nt][1]);
        *reinterpret_cast<half2*>(sOut + sb_row * LDA8 + nt * 16 + tig * 4) = __floats2half2_rn(vgAcc[nt][2], vgAcc[nt][3]);
      }
      __syncthreads();

#pragma unroll
      for (int p = tid; p < R * 8; p += 128) {
        const int r = p >> 3, q = p & 7;
        if (rowBase + r < S)
          *reinterpret_cast<uint4*>(gate + ((size_t)(rowBase + r) * n + tok) * CM8 + q * 8) =
              *reinterpret_cast<const uint4*>(sOut + r * LDA8 + q * 16);
      }
      __syncthreads();
    }
    if (h == 1) {
      __syncthreads();
      if (it + 1 == nIter) PDL_TRIGGER();
#pragma unroll
      for (int col = colBase; col < O; col += 16) {
        const int cg = col >> 3, cl = col & 7;
        const size_t rowL = (size_t)cg * ((size_t)nPad8 * 8) + (size_t)(tok >> 3) * 64 + (size_t)cl * 8 + (tok & 7);
        *reinterpret_cast<uint4*>(Lcg8 + rowL * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT + col * TSTR + seg);
        const int rCol = (col & ~15) + 8 * ((col >> 1) & 1) + 2 * ((col >> 2) & 3) + (col & 1);
        *reinterpret_cast<uint4*>(Rt8 + (size_t)(tok * O + rCol) * Sp + s0 + seg) = *reinterpret_cast<const uint4*>(sT + (O + col) * TSTR + seg);
      }
      if (it + 1 < nIter) __syncthreads();
    } else {
      __syncthreads();
    }
  }
}
}  // namespace gopm
