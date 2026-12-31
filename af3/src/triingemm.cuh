// triingemm.cuh - triingemm's launchers, host state, and the kernels that are not compiled apart
#pragma once
#include "fused256.cuh"
#include "tinw90.cuh"       // (Hopper: the wide pair's input on wgmma - a weight tile resident a block)
#include "triingemm_dev.cuh"
#ifndef LF_TRIINGEMM_TU_SPLIT          // a port without a unit of its own for these kernels compiles them here, as before
#include "triingemm_kernels.cuh"
#endif
inline const half* triInGemmWeights(const std::string& pre, int C, bool direct = false) {
  // (a derived weight: forgotten with the others - see Wbf in common.cuh for what a kept one cost)
  static LF_TLS std::map<std::string, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, p] : cache) CK(cudaFreeAsync(p, STREAM)); cache.clear(); }); hooked = true; }
  const auto key = direct ? pre + ".tin16" : pre;
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  size_t nel = (size_t)(C / 32 + (C + 127) / 128) * C * 128;
  half* w = poolAllocT<half>(nel);
  packMark();
  triInGemmPackK<<<blocks(nel), 256, 0, STREAM>>>(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), C, w, direct);
  return cache[key] = w;
}
template <int C, class TA>
inline bool triInGemm(const float* pair, const float* mask, const float* sc, const float* of, const std::string& pre, TA* a, TA* b,
                      half* t2, int n, int np, size_t cs, bool tr = false) {
  // (from 384 channels: at 256 the LN pass it needs costs more than the GEMM saves - protenix2's trunk 713 -> 719 ms,
  // where OpenDDE's goes 1453 -> 1422 and IntelliFold-2's 2309 -> 2261; on FP8 tensor-core cards (sm_89, sm_120),
  // TA = __nv_fp8_e4m3 writes 1-byte e4m3 operands with 16-byte uint4 stores and tr = !outgoing so C = 384/512 take
  // fp8GemmTN: 12.3 ms vs 21.9 ms/pass on OpenDDE and 12.7 ms vs 21.8 ms/pass on IntelliFold-2 on RTX PRO 6000)
  constexpr size_t smem = triInGemmSmem();
  if (C < 384 || !fitsSmem(smem)) return false;
  if constexpr (C == 384 && std::is_same_v<TA, __nv_bfloat16>) {
    static const bool h100 = [] {
      if (!hopperKernels()) return false;
      int dev, sms; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
      return sms >= 114;
    }();
    if (h100 && !tr && !tinw90::enabled() && np % 8 == 0 && cs == (size_t)np * np && n >= h90TriMin()) {
      const half* w = triInGemmWeights(pre, C, true);
      half* x = scratch<half>("tri.lnplane", cs * C);
      WITH_PAIR_T(lnPlaneK<C, PT, false><<<(unsigned)(cs / 8), 256, 0, STREAM>>>(pair, x, n, np, sc, of));
      tinw90::run16(x, w, mask, a, b, t2, n, np);
      return true;
    }
  }
  const half* Wg = triInGemmWeights(pre, C);
  size_t pp = (size_t)np * np, rowTiles = (pp + 127) / 128;
  constexpr int NT = C / 32 + (C + 127) / 128;
  half* X = scratch<half>("tri.lnplane", pp * C);
  dim3 grid = rowTiles <= 65535 ? dim3(NT, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * NT), 1);
  if (tr) {
    if constexpr (C == 384 || C == 512) {
      if (uint8_t* x8 = tinw90::plane<C>(pp)) {      // (a Hopper card: the plane e4m3 straight from the LayerNorm)
        WITH_PAIR_T(lnPlaneK<C, PT, true, true><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, reinterpret_cast<half*>(x8), n, np, sc, of));
        tinw90::run<C>(x8, Wg, pre, mask, a, b, t2, n, np, cs, true, sizeof(TA) == 1);
        return true;
      }
    }
    WITH_PAIR_T(lnPlaneK<C, PT, true><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, X, n, np, sc, of));
    static LF_TLS bool attrT = false;
    if (!attrT) { smemAttr((triInGemmK<C, TA, true>), (int)smem); attrT = true; }
    triInGemmK<C, TA, true><<<grid, 128, smem, STREAM>>>(X, pair, mask, Wg, a, b, t2, n, np, cs);
  } else {
    if constexpr (C == 384 || C == 512) {
      if (uint8_t* x8 = tinw90::plane<C>(pp)) {      // (a Hopper card: the plane e4m3 straight from the LayerNorm)
        WITH_PAIR_T(lnPlaneK<C, PT, false, true><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, reinterpret_cast<half*>(x8), n, np, sc, of));
        tinw90::run<C>(x8, Wg, pre, mask, a, b, t2, n, np, cs, false, sizeof(TA) == 1);
        return true;
      }
    }
    WITH_PAIR_T(lnPlaneK<C, PT, false><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, X, n, np, sc, of));
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((triInGemmK<C, TA, false>), (int)smem); attr = true; }
    triInGemmK<C, TA, false><<<grid, 128, smem, STREAM>>>(X, pair, mask, Wg, a, b, t2, n, np, cs);
  }
  return true;
}
