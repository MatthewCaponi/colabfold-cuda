// fused256.cuh - fused256's launchers, host state, and the kernels that are not compiled apart
#pragma once
#include "fusedtriangle.cuh"
#include "tout90.cuh"      // (Hopper: the triangle output kernel on wgmma)
#include "toutw90.cuh"     // (Hopper: wide-pair 384/512-ch triangle output on wgmma)
#include "fused256_dev.cuh"
#ifndef LF_FUSED256_TU_SPLIT          // a port without a unit of its own for these kernels compiles them here, as before
#include "fused256_kernels.cuh"
#endif
// transitionUpK's weights as it streams them (see tileColumns): 2 C I halves, each half's
// 32-column tiles [C][32] contiguous
inline void tileTransitionUp(const half* W1, int C, int I, half* out) {
  tileColumns(W1, C, 2 * I, 0, I, 32, out);
  tileColumns(W1, C, 2 * I, I, I, 32, out + (size_t)C * I);
}

// The rows one full wave of transitionUpK<C, WARPS> covers - the blocks every multiprocessor holds at
// once, times the multiprocessors, times a block's 16 * WARPS rows - so a caller that chunks its rows can
// chunk in whole waves. A chunk of 32768 rows was 256 blocks on an A100 at two a multiprocessor, 1.19
// waves: two rounds with the second nearly empty, then a 25-block tail at 0.12 waves - five rounds of the
// device where three do (Nsight Compute, ESMFold2 at 262 tokens).
template <int C, int WARPS, int NC = 32, int XROUNDS = 1>
size_t transitionUpWaveRows(size_t smem) {
  static LF_TLS size_t rows = [smem] {
    smemAttr((transitionUpK<C, WARPS, NC, XROUNDS>), (int)smem);
    int perSm = 0, dev = 0, sms = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, transitionUpK<C, WARPS, NC, XROUNDS>, 32 * WARPS, smem));
    CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return (size_t)std::max(1, perSm) * sms * 16 * WARPS;
  }();
  return rows;
}
// ...and the largest whole number of those waves inside a budget of rows (at least one wave)
template <int C, int WARPS, int NC = 32, int XROUNDS = 1>
size_t transitionUpChunkRows(size_t smem, size_t budgetRows) {
  size_t wave = transitionUpWaveRows<C, WARPS, NC, XROUNDS>(smem);
  return std::max<size_t>(1, budgetRows / wave) * wave;
}

inline const half* triangleOutTiles(const half* Wout, int C, int NC) {
  static LF_TLS std::map<std::pair<const half*, int>, half*> tiles;
  static LF_TLS std::vector<half*> chunks; static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (half* p : chunks) CK(cudaFreeAsync(p, STREAM)); chunks.clear(); tiles.clear(); used = have = 0; });
    hooked = true;
  }
  auto it = tiles.find({Wout, NC});
  if (it != tiles.end()) return it->second;
  size_t n = ((size_t)C * C + 127) / 128 * 128;
  if (used + n > have) {
    have = std::max<size_t>(n, (size_t)8 << 20);
    chunks.push_back(poolAllocT<half>(have)); used = 0;
  }
  half* out = chunks.back() + used; used += n;
  tileColumns(Wout, C, C, 0, C, NC, out);
  return tiles[{Wout, NC}] = out;
}

// the triangle's output side, launched: the bf16 tile at 16-column stages (the float tile's arm removed in 40aeaf6)
// NCO: the output columns a weight stage holds on the bf16 tile's unbiased form (the last block): 16, or 32 (half the
// stage barriers for twice the stage bytes - a card's choice, ef2/src/trunk.cuh)
template <int C, int WARPS, class TP = float, class T2 = half, int NCO = 16>
void triangleOutRun(const TP* prod, const float* sc, const float* of, const half* Wout, const T2* t2, float* pair,
                    int L, int Lp, const float* ob = nullptr, RectMap rm = {}, const half* wtIn = nullptr, bool tc = true) {
  // (a B200: pair_tc5.cuh; tc false: the mma.sync forms there too - test_pair_tc5 compares the two)
  if constexpr (C == 128 && std::is_same_v<TP, __nv_bfloat16> && std::is_same_v<T2, half>)
    if (tc && !rm.J && !wtIn && ptc::triOutTcRun(PAIR16, prod, sc, of, Wout, t2, pair, L, Lp, ob)) return;
  // (a Hopper card: tout90.cuh)
  if constexpr (C == 128 && std::is_same_v<TP, __nv_bfloat16> && std::is_same_v<T2, half>)
    if (tc && !rm.J && Wout && tout90::run<TOUT90_R, TOUT90_NST>(PAIR16, prod, sc, of, Wout, t2, pair, L, Lp, ob)) return;      // (with a bias: AlphaFold 2's)
  // (a Hopper card: toutw90.cuh, wide pairs 384 / 512 channels)
  if constexpr ((C == 384 || C == 512) && std::is_same_v<TP, __nv_bfloat16> && std::is_same_v<T2, half>)
    if (tc && !rm.J && !ob && Wout && toutw90::run<C>(PAIR16, prod, sc, of, Wout, t2, pair, L, Lp)) return;
  if constexpr (!std::is_same_v<T2, half>)          // (an e4m3 gate: the bf16 tile's forms, below, alone take one)
    if (sizeof(TP) != 2) { fprintf(stderr, "triangleOutRun: an e4m3 gate wants the bf16 tile and product\n"); lfExit(1); }
  if (rm.J && sizeof(TP) != 2) { fprintf(stderr, "triangleOutRun: a rectangle wants the bf16 product and tile\n"); lfExit(1); }
  constexpr int R = 16 * WARPS;
  size_t P = (size_t)L * L;
  const half* wt = wtIn ? wtIn : triangleOutTiles(Wout, C, ob && sizeof(TP) == 4 ? 32 : 16);
  if constexpr (C <= 128) {
    if (ob) {
      // AF2's output bias - and its f32 product kept f32 in the tile, as AF2's own kernels keep it (the bf16 tile
      // read the triangle's update 2e-3 off theirs; a float tile at 128 channels is ~34 KB, inside a T4)
      if constexpr (sizeof(TP) == 4 && !std::is_same_v<T2, half>) { fprintf(stderr, "triangleOutRun: an e4m3 gate wants the bf16 product\n"); lfExit(1); }
      else if constexpr (sizeof(TP) == 4) {
        constexpr size_t smem = triangleOutSmem<C, WARPS, float, 32, TP>();
        WITH_PAIR_T(
          static LF_TLS bool attr = false;
          if (!attr) { smemAttr((triangleOutK<C, WARPS, float, 32, TP, true, PT>), (int)smem); attr = true; }
          triangleOutK<C, WARPS, float, 32, TP, true, PT><<<(unsigned)((P + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
            prod, sc, of, wt, t2, pair, L, Lp, ob));
      } else {
        // ...or a bf16 product (AF2's streaming triangle on an A100, as AF3's: its narrow path's product is bf16 too) - the
        // bf16 tile at 16-column stages, the bias in the same epilogue
        // (T2: AF2's e4m3 gate on an FP8 card - fp8pair.cu's triIn8K writes it - decoded as the half one is)
        constexpr size_t smem = triangleOutSmem<C, WARPS, __nv_bfloat16, 16, TP>();
        constexpr bool vec = sizeof(TP) == 2;
        constexpr int MB = WARPS == 4 ? 4 : 1;                       // (the kernel's own default at NC 16, C <= 128)
        size_t rows = rm.J ? rm.size : vec ? (size_t)Lp * Lp : P;
        WITH_PAIR_T(
          static LF_TLS bool attr = false;
          if (!attr) { smemAttr((triangleOutK<C, WARPS, __nv_bfloat16, 16, TP, true, PT, MB, T2>), (int)smem); attr = true; }
          triangleOutK<C, WARPS, __nv_bfloat16, 16, TP, true, PT, MB, T2><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
            prod, sc, of, wt, t2, pair, L, Lp, ob, rm));
      }
      return;
    }
  }
  {
    constexpr size_t smem = triangleOutSmem<C, WARPS, __nv_bfloat16, NCO, TP>();
    constexpr bool vec = sizeof(TP) == 2;                       // the padded rows (triangleOutK's VEC)
    constexpr int MB = NCO != 16 ? (C == 256 && WARPS == 4 ? 2 : 1) : (C == 64 && WARPS == 4) ? OPUS_C64_MINB_OUT : (C <= 128 && WARPS == 4) ? 4 : (C == 256 && WARPS == 4) ? 3 : 1;   // (the kernel's own default at NC 16)
    const half* wtG = NCO == 16 ? wt : triangleOutTiles(Wout, C, NCO);
    size_t rows = rm.J ? rm.size : vec ? (size_t)Lp * Lp : P;
    WITH_PAIR_T(
      static LF_TLS bool attr = false;
      if (!attr) { smemAttr((triangleOutK<C, WARPS, __nv_bfloat16, NCO, TP, false, PT, MB, T2>), (int)smem); attr = true; }
      triangleOutK<C, WARPS, __nv_bfloat16, NCO, TP, false, PT, MB, T2><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(prod, sc, of, wtG, t2, pair, L, Lp, nullptr, rm));
  }
}

// The triangle's input kernel while its 64-row blocks fit the card in ONE wave (triInSK, a bf16 pair's a and b at 128
// channels): four warp sets a block where every block has an SM to itself (to 83 residues on an A100), two sets where
// an SM holds three (to 144). false: not taken - past that the streaming kernels. A100, the fold: 68 residues
// 55.0 -> 52.8 ms, 88 70.2 -> 63.7, 112 77.7 -> 71.4, 128 92.3 -> 88.3, 144 104.1 -> 100.8. (128-row blocks of two
// sets lose to both: 128 residues 94.2, 160 118.8 against the streaming kernel's 116.8.)
inline bool triInSets(const float* pair, const float* mask, const float* lnS, const float* lnO, const half* wt,
                      __nv_bfloat16* a, __nv_bfloat16* b, half* t2, int L, int Lp, size_t plane, const float* bias) {
  using B = __nv_bfloat16;
  static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  static const int perSm = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev)); return n; }();
  if (!smallSetsCard()) return false;
  const size_t nb64 = (plane + 63) / 64;
  const size_t s44 = triInSSmem<128, 4, 4, B>(), s42 = triInSSmem<128, 4, 2, B>();
  const auto seats = [&](size_t smem) { return (size_t)sms * ((size_t)perSm / (smem + 1024)); };
#define TRI_IN_SETS(RW, SETS, smem, nb) \
  WITH_PAIR_T( \
    if (bias) { \
      static LF_TLS bool attr = false; \
      if (!attr) { smemAttr((triInSK<128, RW, SETS, B, PT, true>), (int)(smem)); attr = true; } \
      triInSK<128, RW, SETS, B, PT, true><<<(unsigned)(nb), 32 * RW * SETS, smem, STREAM>>>(pair, mask, lnS, lnO, wt, a, b, t2, L, Lp, plane, bias); \
    } else { \
      static LF_TLS bool attr = false; \
      if (!attr) { smemAttr((triInSK<128, RW, SETS, B, PT, false>), (int)(smem)); attr = true; } \
      triInSK<128, RW, SETS, B, PT, false><<<(unsigned)(nb), 32 * RW * SETS, smem, STREAM>>>(pair, mask, lnS, lnO, wt, a, b, t2, L, Lp, plane, bias); \
    })
  if (nb64 <= (size_t)sms && fitsSmem(s44)) { TRI_IN_SETS(4, 4, s44, nb64); return true; }
  if (nb64 <= seats(s42)) { TRI_IN_SETS(4, 2, s42, nb64); return true; }
#undef TRI_IN_SETS
  return false;
}

// The triangle's output kernel where every 64-row block has an SM to itself (triOutSK, two warp sets - a set a half of
// the output columns: a call at 68 residues 12.9 -> 12.0 us, the fold 50.2 -> 49.7 ms; four sets 50.6). false: not taken.
inline bool triOutSets(const __nv_bfloat16* prod, const float* cnS, const float* cnO, const half* Wout, const float* bias,
                       const half* t2, float* pair, int L, int Lp, size_t plane) {
  using B = __nv_bfloat16;
  static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  const size_t nb = (plane + 63) / 64, smem = triOutSSmem<128, 4, 2, B>();
  if (!smallSetsCard() || nb > (size_t)sms || !fitsSmem(smem)) return false;   // (bias: AF2's, or none)
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((triOutSK<128, 4, 2, B, PT>), (int)smem); attr = true; }
    triOutSK<128, 4, 2, B, PT><<<(unsigned)nb, 32 * 4 * 2, smem, STREAM>>>(prod, cnS, cnO, Wout, t2, pair, L, Lp, plane, bias));
  return true;
}

// The triangle attention's input projection while its 64-row blocks fit the card in ONE wave (gridInSK), as
// triInSets below: four warp sets a block where every block has an SM to itself, two to 2.5 blocks an SM (128 residues;
// at 144 the two-set form is 101.3 ms against 100.8). A call at 68 residues 16.3 -> 12.0 us; the fold 68 / 96 / 112 /
// 128 residues 52.7 -> 51.2, 65.7 -> 65.3, 71.4 -> 71.1, 88.3 -> 87.2 ms.
inline bool gridInSets(const float* pair, const float* lnS, const float* lnO, const half* Wq, const float* qb, half* out,
                       int L, size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, const uint8_t* kv8,
                       int C, int NQ, bool swap) {
  static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  static const int perSm = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev)); return n; }();
  if (!smallSetsCard() || C != 128 || NQ != 512 || kv8 || heads > 8) return false;
  const size_t nb = (rows + 63) / 64, s4 = gridInSSmem<128, 512, 4, 4>(), s2 = gridInSSmem<128, 512, 4, 2>();
  const auto seats = [&](size_t smem) { return (size_t)sms * ((size_t)perSm / (smem + 1024)); };
#define GRID_IN_SETS(SETS, smem) \
  WITH_PAIR_T( \
    static LF_TLS bool attr = false; \
    if (!attr) { smemAttr((gridInSK<128, 512, 4, SETS, PT>), (int)(smem)); attr = true; } \
    gridInSK<128, 512, 4, SETS, PT><<<(unsigned)nb, 32 * 4 * SETS, smem, STREAM>>>(pair, lnS, lnO, Wq, out, L, rows, tr, Wb, bias, heads, stride, qb, swap))
  if (nb <= (size_t)sms && fitsSmem(s4)) { GRID_IN_SETS(4, s4); return true; }
  if (nb <= std::min(seats(s2), (size_t)5 * sms / 2)) { GRID_IN_SETS(2, s2); return true; }
#undef GRID_IN_SETS
  return false;
}
