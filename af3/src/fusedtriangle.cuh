// fusedtriangle.cuh - fusedtriangle's launchers, host state, and the kernels that are not compiled apart
// The triangle multiplication's two row-wise halves as one kernel each, on the f16 path (C = 128).
//
//   triInK:  LN(pair) -> [projection | gate] (C x 4C) and the gating linear (C x C):
//            a, b = projection * sigmoid(gate) * mask, written CHANNEL-major for the contraction,
//            and t2 (the output gate's logits) row-major. The LayerNorm'd rows never leave the
//            chip, and neither does the 4C projection the unfused form wrote and read back.
//   triOutK: center-norm of the contraction (channel-major in), the output projection, and
//            pair += t1 * sigmoid(t2) - the centred rows and t1 stay on the chip.
//
// The same skeleton as fusedtransition.cuh: a warp's 16 rows as MMA A fragments in registers, the
// weights streamed through shared memory, outputs straight from the accumulators.
#pragma once
// The small-pair kernels in warp sets (triInSK, gridInSK, triOutSK, gridOutSK, fusedTransitionSK, triOutWK,
// transitionUpSK) and gridOutPK were measured on an A100 only, and on another card they would have replaced kernels
// that were tuned there (an RTX PRO 6000's 16-warp forms, an L4's, a B200's): taken only on compute capability 8.0.
inline bool smallSetsCard() { return ccOf() == 80; }
#include "flash.cuh"
#include <cuda_bf16.h>
#include "fusedtriangle_dev.cuh"
#ifndef LF_FUSEDTRIANGLE_TU_SPLIT          // a port without a unit of its own for these kernels compiles them here, as before
#include "fusedtriangle_kernels.cuh"
#endif

// LayerNorm of a block's R rows into shared memory as f16, a warp a row and several rows' loads in
// flight per warp (one at a time left the loads latency-bound). rowOf(r) is row r's index in x,
// or SIZE_MAX for a row past the end (normalised zeros).
// up to LN_ROWS_IN_FLIGHT rows' loads in flight a warp: 8 where it was 4 (ncu: ~30% of gridInK's stall
// samples were this prologue waiting on DRAM) - 1-3% on triInK, gridInK and the transition, byte-identical;
// 16 measures the same as 8
// The pair in bf16 (AlphaFold 3's own activation precision) while a stack runs on kernels that take it: PAIR16
// says the buffer behind a `float* pair` holds bf16 now, and these kernels read it through PT (their pair element
// type, picked at launch by WITH_PAIR_T). A path that has no bf16 form asks needF32Pair, which refuses rather
// than read bf16 as f32.
inline LF_TLS bool PAIR16 = false;
inline void needF32Pair(const char* where) {
  if (PAIR16) { fprintf(stderr, "%s has no bf16-pair form: the stack should have kept the pair f32\n", where); lfExit(1); }
}
// (#875) which 16-bit format the pair behind PAIR16 has in an f16 build: bf16 where this is set (zPairSet: every width but 128, every card
// but Hopper). Nothing to choose in a bf16 build
inline LF_TLS bool BF16_PAIR = false;
// (#875) a path that adds a bf16 product to the pair in cuBLAS, or reads the pair as bf16: not for an f16 stream
inline void bf16PairOnly(const char* where) {
  if (zs::F16 && !BF16_PAIR) { fprintf(stderr, "%s takes a bf16 pair, the stream is f16 (AF3_Z_F16)\n", where); lfExit(1); }
}
inline void tileColumns(const half* W, int K, int ld, int col0, int cols, int NC, half* out) {
  size_t n8 = (size_t)K * cols / 8;
  tileColumnsK<<<(unsigned)((n8 + 255) / 256), 256, 0, STREAM>>>(W, K, ld, col0, cols, NC, out);
}
inline void tileTriIn(const half* Wpg, const half* Wg, int C, int NC, half* out) {
  size_t n8 = (size_t)5 * C * C / 8;
  tileTriInK<<<(unsigned)((n8 + 255) / 256), 256, 0, STREAM>>>(Wpg, Wg, C, NC, out);
}
inline const half* triInTiles(const half* Wp, const half* Wgate, const half* Wg, int C, int NC = 16) {
  static LF_TLS std::map<std::pair<const half*, int>, half*> tiles;
  static LF_TLS std::vector<half*> chunks; static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (half* p : chunks) CK(cudaFreeAsync(p, STREAM)); chunks.clear(); tiles.clear(); used = have = 0; });
    hooked = true;
  }
  auto it = tiles.find({Wp, NC});
  if (it != tiles.end()) return it->second;
  size_t n = (triInTileHalves(C) + 127) / 128 * 128;
  if (used + n > have) {
    have = std::max<size_t>(n, (size_t)8 << 20);
    chunks.push_back(poolAllocT<half>(have)); used = 0;
  }
  half* out = chunks.back() + used; used += n;
  size_t n8 = (size_t)5 * C * C / 8;
  packMark();
  tileTriIn3K<<<(unsigned)((n8 + 255) / 256), 256, 0, STREAM>>>(Wp, Wgate, Wg, C, NC, out);
  return tiles[{Wp, NC}] = out;
}
inline int warpsFor(size_t rows, std::initializer_list<int> options) {
  int last = 0;
  for (int w : options) { last = w; if ((rows + 16 * w - 1) / (16 * w) >= MIN_BLOCKS) return w; }
  return last;
}
// ...and no more than the device's shared memory allows (a T4's 64 KB): the first option, at or after
// `w`, whose blocks fit; 0 if none does
template <class F> int warpsFitting(int w, std::initializer_list<int> options, F smemFor) {
  bool from = false;
  for (int o : options) { if (o == w) from = true; if (from && fitsSmem(smemFor(o))) return o; }
  return 0;
}
// the launchers on raw pointers (AlphaFold 2 calls these with its own weights and biases), then AF3's by name
template <class TA, int WARPS, bool BIAS>
void triInLaunch(const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wpg,
                 const half* Wg, const float* bias, TA* a, TA* b, half* t2, int n, int np, size_t cs) {
  constexpr int C = 128, R = 16 * WARPS;
  size_t pp = (size_t)np * np;
  size_t smem = (size_t)R * (C + 8) * 2 + 2 * tiStage(C);
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((triInK<C, WARPS, TA, BIAS, PT>), (int)smem); attr = true; }
    triInK<C, WARPS, TA, BIAS, PT><<<(unsigned)((pp + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      pair, mask, lnScale, lnOffset, Wpg, Wg, a, b, t2, n, np, cs, bias));
}
inline size_t triInSmem(int warps) { return (size_t)16 * warps * (128 + 8) * 2 + 2 * tiStage(128); }
template <class TA, bool BIAS = false>
void triInRaw(const float* pair, const float* mask, const float* lnScale, const float* lnOffset, const half* Wpg,
              const half* Wg, const float* bias, TA* a, TA* b, half* t2, int n, int np, size_t cs) {
  switch (warpsFitting(warpsFor((size_t)np * np, {TI_WARPS, 4}), {TI_WARPS, 4}, triInSmem)) {
    case 4: triInLaunch<TA, 4, BIAS>(pair, mask, lnScale, lnOffset, Wpg, Wg, bias, a, b, t2, n, np, cs); break;
    default: triInLaunch<TA, TI_WARPS, BIAS>(pair, mask, lnScale, lnOffset, Wpg, Wg, bias, a, b, t2, n, np, cs);
  }
}
template <class TA>
void triIn128(const float* pair, const float* mask, const std::string& pre, const std::string& pg,
              TA* a, TA* b, half* t2, int n, int np, size_t cs) {
  triInRaw<TA>(pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), Wh(pg), Wh(pre + ".gatingLinear"),
               nullptr, a, b, t2, n, np, cs);
}
// the three fused triangle kernels fit this device - at 4 warps if not 8: an L4's 99 KB a block takes the
// output kernel at 4 (71 KB; 104 KB at 8); a T4's 64 KB takes none, and the unfused path runs there
template <class TP> bool triFusedFits() {
  return fitsSmem(triInSmem(4)) && fitsSmem(std::min(triOutPSmem<TP>(4), triOutSmem<TP>(4)));
}
template <class TP, int WARPS, bool BIAS>
void triOutLaunch(const TP* prod, const float* cnScale, const float* cnOffset, const half* Wout, const float* bias,
                  const half* t2, float* pair, int n, int np, size_t cs) {
  constexpr int C = 128, R = 16 * WARPS;
  size_t pp = (size_t)np * np;
  if (fitsSmem(triOutPSmem<TP>(WARPS))) {
    size_t smem = triOutPSmem<TP>(WARPS);
    size_t tiles = (pp + R - 1) / R;
    WITH_PAIR_T(
      static LF_TLS int grid = 0;
      if (!grid) {
        smemAttr((triOutPK<C, WARPS, TP, BIAS, PT>), (int)smem);
        int perSm = 0, sms = 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm, triOutPK<C, WARPS, TP, BIAS, PT>, 32 * WARPS, smem));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        grid = std::max(1, perSm) * sms;
      }
      triOutPK<C, WARPS, TP, BIAS, PT><<<(unsigned)std::min<size_t>(grid, tiles), 32 * WARPS, smem, STREAM>>>(
        prod, cnScale, cnOffset, Wout, t2, pair, n, np, cs, bias));
    return;
  }
  size_t smem = (size_t)C * (C + 8) * 2 + (size_t)R * (C + 8) * 2 + (size_t)C * (R + 16 / sizeof(TP)) * sizeof(TP);
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((triOutK<C, WARPS, TP, BIAS, PT>), (int)smem); attr = true; }
    triOutK<C, WARPS, TP, BIAS, PT><<<(unsigned)((pp + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      prod, cnScale, cnOffset, Wout, t2, pair, n, np, cs, bias));
}
template <class TP, bool BIAS = false>
void triOutRaw(const TP* prod, const float* cnScale, const float* cnOffset, const half* Wout, const float* bias,
               const half* t2, float* pair, int n, int np, size_t cs) {
  if (warpsFor((size_t)np * np, {TO_WARPS, 4}) == TO_WARPS &&
      fitsSmem(std::min(triOutPSmem<TP>(TO_WARPS), triOutSmem<TP>(TO_WARPS))))
    triOutLaunch<TP, TO_WARPS, BIAS>(prod, cnScale, cnOffset, Wout, bias, t2, pair, n, np, cs);
  else triOutLaunch<TP, 4, BIAS>(prod, cnScale, cnOffset, Wout, bias, t2, pair, n, np, cs);
}
template <class TP>
void triOut128(const TP* prod, const std::string& pre, const half* t2, float* pair, int n, int np, size_t cs) {
  triOutRaw<TP>(prod, W(pre + ".centerNormScale"), W(pre + ".centerNormOffset"), Wh(pre + ".outputProjection"), nullptr,
                t2, pair, n, np, cs);
}
// (Hopper: the single track's pair logits on wgmma - lnh90.cuh, included below once the helpers it shares are)
namespace lnh90 { inline bool run(bool pair16, const float* x, const float* scale, const float* offset, const half* W, float* out, size_t rows, const float* rowBias); }
template <int N, int C = 128>
inline void lnHeadsRaw(const float* x, const float* scale, const float* offset, const half* w, float* out, size_t rows,
                       half* biasOut = nullptr, int L = 0, int H = 0, int stride = 0, bool tr = false, size_t r0 = 0,
                       const float* pairMask = nullptr, const float* rowBias = nullptr) {
  constexpr int WARPS = 8, R = 16 * WARPS;      // (raw pointers: AF2's pair-bias pass)
  size_t smem = (size_t)R * (C + 8) * 2 + (size_t)C * (N + 8) * 2;
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((lnHeadsK<C, N, WARPS, PT>), (int)smem); attr = true; }
    lnHeadsK<C, N, WARPS, PT><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      x, scale, offset, w, out, rows, biasOut, L, H, stride, tr, r0, pairMask, rowBias));
}
template <int N, int C = 128>
inline void lnHeads128(const float* x, const std::string& scale, const std::string& offset, const std::string& w,
                       float* out, size_t rows, const float* rowBias = nullptr) {
  if constexpr (N == 16 && C == 128)       // (a Hopper card: lnh90.cuh)
    if (lnh90::run(PAIR16, x, W(scale), W(offset), Wh(w), out, rows, rowBias)) return;
  lnHeadsRaw<N, C>(x, W(scale), W(offset), Wh(w), out, rows, nullptr, 0, 0, 0, false, 0, nullptr, rowBias);
}
// the launchers on raw pointers (AF2 calls these with its own weights and biases), then AF3's by name
template <int WARPS, int NCI = 64, int C = 128, int MT = 1>
void gridInAt(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, const float* qb, half* out,
              int n, size_t q0, size_t rows, bool tr, const half* Wb, half* bias, int heads, int stride, bool swap,
              uint8_t* kv8 = nullptr, uint8_t* vt8 = nullptr, size_t wlo = 0, size_t whi = SIZE_MAX) {
  constexpr int NQ = 4 * C, R = 16 * WARPS * MT;
  size_t smem = gridInSmem(WARPS, NCI, C);
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((gridInK<C, NQ, WARPS, PT, NCI, MT>), (int)smem); attr = true; }
    gridInK<C, NQ, WARPS, PT, NCI, MT><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      pair, lnScale, lnOffset, Wq, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, qb, kv8, vt8, wlo, whi));
}
inline size_t gridOutSmem(int warps, int C = 128) { return (size_t)C * (C + 8) * 2 + (size_t)16 * warps * (C + 8) * 2; }
inline bool gridFusedFits(int C = 128) { return fitsSmem(gridInSmem(2, 64, C)) && fitsSmem(gridOutSmem(2, C)); }
#include "pair_tc5.cuh"
#include "trans90.cuh"    // (Hopper: the pair transition, and the PTX helpers gin90.cuh shares)
#include "gin90.cuh"      // (Hopper: this projection on wgmma)
template <int C = 128>
inline void gridInRaw(const float* pair, const float* lnScale, const float* lnOffset, const half* Wq, const float* qb,
                      half* out, int n, size_t q0, size_t rows, bool tr, const half* Wb = nullptr, half* bias = nullptr,
                      int heads = 0, int stride = 0, bool swap = false, uint8_t* kv8 = nullptr, bool wide = false,
                      uint8_t* vt8 = nullptr, size_t wlo = 0, size_t whi = SIZE_MAX, bool tc = true) {
  // a B200: its common AF3 form on tcgen05 (pair_tc5.cuh; tc false: gridInK there too - test_pair_tc5 compares the two)
  if (C == 128 && tc && ptc::gridInTcRun(PAIR16, pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi)) return;
  // a Hopper card: the same on wgmma (gin90.cuh; tc false: gridInK there too - test_gin90 compares the two)
  if (C == 128 && tc && gin90::run(PAIR16, pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi)) return;
  // wide (AF2 on sm_12x): 16 warps, 256 rows a block, the weight in 16-column stages to fit (88 KB) - each stage spread
  // over twice the rows: an RTX PRO 6000's 1,000-residue triangle attention 3.63 -> 3.41 ms a call (--bench-pair: 16
  // warps at 32-column stages 3.43, at the 64-column ones 3.63), bit-identical
  if (wide && (rows + 255) / 256 >= MIN_BLOCKS && fitsSmem(gridInSmem(16, 16, C))) {
    gridInAt<16, 16, C>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi);
    return;
  }
  // a T4 (64 KB an SM): 4 warps at two 16-row tiles each (MT=2, 128 rows a block) and 32-column stages, with prologue Xs
  // aliasing stage 1 of Wst + YsBase (27.0 KB a block -> 2 blocks = 8 warps = 256 rows an SM, and half the shared-memory
  // ldsm4t weight reads per row)
  if (GI_T4_NC && ccMajor() < 8 && (rows + 127) / 128 >= (size_t)MIN_BLOCKS && fitsSmem(gridInSmem(4, GI_T4_NC, C))) {
    gridInAt<4, GI_T4_NC, C, 2>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi);
    return;
  }
  switch (warpsFitting(warpsFor(rows, {GI_WARPS, 4, 2}), {GI_WARPS, 4, 2}, [](int w) { return gridInSmem(w, 64, C); })) {
    case 2: gridInAt<2, 64, C>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi); break;
    case 4: gridInAt<4, 64, C>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi); break;
    default: gridInAt<GI_WARPS, 64, C>(pair, lnScale, lnOffset, Wq, qb, out, n, q0, rows, tr, Wb, bias, heads, stride, swap, kv8, vt8, wlo, whi);
  }
}
template <int C = 128>
inline void gridIn128(const float* pair, const std::string& pre, const std::string& wq, half* out, int n, size_t q0,
                      size_t rows, bool tr, const half* Wb = nullptr, half* bias = nullptr, int heads = 0,
                      int stride = 0, bool swap = false, uint8_t* kv8 = nullptr, const float* qb = nullptr,
                      bool wide = false, uint8_t* vt8 = nullptr, size_t wlo = 0, size_t whi = SIZE_MAX) {
  gridInRaw<C>(pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"), Wh(wq), qb ? qb - 3 * C : nullptr, out, n, q0, rows, tr, Wb, bias,
               heads, stride, swap, kv8, wide, vt8, wlo, whi);
}
template <int WARPS, int WQ = 1, int C = 128>
void gridOutAt(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  constexpr int WD = C, R = 16 * WARPS;
  size_t smem = (size_t)WD / WQ * (C + 8) * 2 + (size_t)R * (WD + 8) * 2;
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((gridOutK<C, WD, WARPS, PT, WQ>), (int)smem); attr = true; }
    gridOutK<C, WD, WARPS, PT, WQ><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(gathered, Wout, pair, n, q0, rows, tr, ob));
}
// a small pair, a 64-row block an SM: two warp sets (gridOutSK). false: not taken
template <int C = 128>
inline bool gridOutSets(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  static const int smsS = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  if constexpr (C == 128) {
    const size_t smemS = gridOutSSmem<128, 4, 2>();
    if (smallSetsCard() && q0 == 0 && (rows + 63) / 64 <= (size_t)smsS && fitsSmem(smemS)) {
      WITH_PAIR_T(
        static LF_TLS bool attrS = false;
        if (!attrS) { smemAttr((gridOutSK<128, 4, 2, PT>), (int)smemS); attrS = true; }
        gridOutSK<128, 4, 2, PT><<<(unsigned)((rows + 63) / 64), 256, smemS, STREAM>>>(gathered, Wout, pair, n, rows, tr, ob));
      return true;
    }
  }
  return false;
}
// gridOutPK launched: 8 warps a block (128-row tiles), two blocks an SM, where the rows are more tiles than the card
// seats and an SM's shared memory holds two (an A100's 164 KB; 70 KB a block). AF2 on the A100, a warm pass's
// calls: 192 residues 29.5 -> 26.6 us, 256 46.5 -> 42.8, 320 68.5 -> 67.4, 448 126.1 -> 121.7, 522 169.8 -> 163.6.
// (4 warps at three blocks an SM 44.5 at 256, 4 warps with the next tile's rows in flight 43.6, 2 warps 47.3)
template <int C = 128>
inline bool gridOutPersist(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr) {
  if (gridOutSets<C>(gathered, Wout, ob, pair, n, q0, rows, tr)) return true;
  // (measured on AF2's bf16 pair at 128 channels only: an f32 pair's residual rows and f32 accumulators spill at this
  // block's 128 registers - 192 bytes of stack - and the 64-channel template stack was never timed)
  if (C != 128 || !PAIR16) return false;
  constexpr int WARPS = 8, R = 16 * WARPS, SEAT = 2;
  const size_t smem = gridOutSmem(WARPS, C), tiles = (rows + R - 1) / R;
  static const int seats = [] {
    int dev, sms = 0, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    return (size_t)perSm >= SEAT * (gridOutSmem(WARPS, C) + 1024) ? sms * SEAT : 0;
  }();
  if (!smallSetsCard() || !seats || !fitsSmem(smem) || tiles <= (size_t)seats) return false;
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((gridOutPK<C, WARPS, PT, 1, SEAT>), (int)smem); attr = true; }
    gridOutPK<C, WARPS, PT, 1, SEAT><<<(unsigned)seats, 32 * WARPS, smem, STREAM>>>(gathered, Wout, pair, n, q0, rows, tr, ob));
  return true;
}
#include "gout90.cuh"     // (Hopper: this projection on wgmma)
#include "lnh90.cuh"
#include "opmout90.cuh"
#include "opm16fused90.cuh"
template <int C = 128>
// (tc false: the mma.sync form where tcgen05 would run - a B200; test_pair_tc5 compares the two)
// (persist: gridOutPK where it applies - AF2 asks for it)
inline void gridOutRaw(const half* gathered, const half* Wout, const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr,
                       bool tc = true, bool persist = false) {
  if (C == 128 && tc && ptc::gridOutTcRun(PAIR16, gathered, Wout, ob, pair, n, q0, rows, tr)) return;   // (a B200: pair_tc5.cuh)
  if (C == 128 && tc && gout90::run(PAIR16, gathered, Wout, ob, pair, n, q0, rows, tr)) return;      // (a Hopper card: gout90.cuh)
  if (persist && gridOutPersist<C>(gathered, Wout, ob, pair, n, q0, rows, tr)) return;
  // 4 warps where an SM holds three of their blocks (an A100's 164 KB): the 8-warp block's 166 registers a thread and
  // 70 KB held one block an SM, the kernel latency-bound at 41% of the memory's bandwidth - 212 -> 149 ms of a 988-token
  // fold, byte-identical. A part with ~100 KB an SM holds one block of either and keeps the eight
  static const bool four = [] {
    int dev, perSm = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
    const size_t lim = (size_t)perSm;
    return lim >= 3 * (gridOutSmem(4, C) + 1024);
  }();
  // a part without cp.async (a T4): the weight a quarter at a time, two 4-warp blocks an SM (gridOutK's WQ)
  if (GO_QUARTERS && ccMajor() < 8 && (rows + 63) / 64 >= (size_t)MIN_BLOCKS && fitsSmem((size_t)(C / 4) * (C + 8) * 2 + (size_t)64 * (C + 8) * 2)) {
    gridOutAt<4, 4, C>(gathered, Wout, ob, pair, n, q0, rows, tr);
    return;
  }
  switch (four && fitsSmem(gridOutSmem(4, C)) && (rows + 63) / 64 >= (size_t)MIN_BLOCKS ? 4
          : warpsFitting(warpsFor(rows, {GO_WARPS, 4, 2}), {GO_WARPS, 4, 2}, [](int w) { return gridOutSmem(w, C); })) {
    case 2: gridOutAt<2, 1, C>(gathered, Wout, ob, pair, n, q0, rows, tr); break;
    case 4: gridOutAt<4, 1, C>(gathered, Wout, ob, pair, n, q0, rows, tr); break;
    default: gridOutAt<GO_WARPS, 1, C>(gathered, Wout, ob, pair, n, q0, rows, tr);
  }
}
template <int C = 128>
inline void gridOut128(const half* gathered, const std::string& w, float* pair, int n, size_t q0, size_t rows, bool tr,
                       const float* ob = nullptr) {
  gridOutRaw<C>(gathered, Wh(w), ob, pair, n, q0, rows, tr);
}
