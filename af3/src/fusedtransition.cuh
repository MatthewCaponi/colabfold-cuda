// fusedtransition.cuh - fusedtransition's launchers, host state, and the kernels that are not compiled apart
#pragma once
#include "fusedtriangle.cuh"
#include "fusedtransition_dev.cuh"
#ifndef LF_FUSEDTRANSITION_TU_SPLIT          // a port without a unit of its own for these kernels compiles them here, as before
#include "fusedtransition_kernels.cuh"
#endif
// W1 as fusedTransitionK streams it: NC-column tiles [C][NC] contiguous (tileColumns), a's then b's
// (RELU: the one half). From W1 itself each 16-byte piece of a stage was a row from its neighbour's,
// and a cp.async write takes a shared wavefront per global row: 50% of the kernel's shared wavefronts
// were excess, nearly all of them those writes (Nsight Compute, AF3 at 1,044 tokens)
// Made once a weight and kept (128-256 KB each): tiled per call it was two launches a transition, 1.2 ms
// of a 68-token AF3 fold's 117. Forgotten with the derived weights (FORGET_HOOKS), which rebuild W1 itself.
template <bool RELU>
inline const half* transitionW1Tiles(const half* W1, int C, int I, int NC) {
  static LF_TLS std::map<std::pair<const half*, int>, half*> tiles;
  static LF_TLS std::vector<half*> chunks; static LF_TLS size_t used = 0, have = 0;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { for (half* p : chunks) CK(cudaFreeAsync(p, STREAM)); chunks.clear(); tiles.clear(); used = have = 0; });
    hooked = true;
  }
  auto it = tiles.find({W1, NC});
  if (it != tiles.end()) return it->second;
  size_t n = ((size_t)C * I * (RELU ? 1 : 2) + 127) / 128 * 128;
  if (used + n > have) {
    have = std::max<size_t>(n, (size_t)8 << 20);
    chunks.push_back(poolAllocT<half>(have)); used = 0;
  }
  half* out = chunks.back() + used; used += n;
  if constexpr (RELU) tileColumns(W1, C, I, 0, I, NC, out);
  else { tileColumns(W1, C, 2 * I, 0, I, NC, out); tileColumns(W1, C, 2 * I, I, I, NC, out + (size_t)C * I); }
  return tiles[{W1, NC}] = out;
}
// x += ReLU(LN(x) W1 + b1) W2 + b2 at C 256 on bf16 rows, the split form above at WM 4; false where the device cannot
// hold its block (99 KB)
inline bool fusedTransitionSplit256(float* x, size_t rows, int I, const float* lnScale, const float* lnOffset, const half* W1,
                                    const half* W2, const float* b1, const float* b2) {
  constexpr int C = 256, WM = 4, R = 16 * WM;
  constexpr size_t smem = ftSplitSmem<C, WM>();
  if (I % FTS_NC || !fitsSmem(smem)) return false;
  using PT = __nv_bfloat16;
  const half* w1t = transitionW1Tiles<true>(W1, C, I, FTS_NC);
  static LF_TLS bool attr = false;
  if (!attr) { smemAttr((fusedTransitionSplitK<C, WM, PT>), (int)smem); attr = true; }
  fusedTransitionSplitK<C, WM, PT><<<(unsigned)((rows + R - 1) / R), 64 * WM, smem, STREAM>>>(x, lnScale, lnOffset, w1t, W2, rows, I, b1, b2);
  return true;
}

// The pair transition where every 64-row block has an SM to itself (fusedTransitionSK, four warp sets: to 83 residues
// on an A100): a call at 68 residues 23.9 -> 18.6 us, the fold 51.2 -> 50.5 ms. false: not taken. (Two sets where an
// SM holds two or three blocks lose: 96 / 112 / 128 / 144 residues 65.3 -> 66.5, 71.1 -> 71.9, 87.2 -> 89.9,
// 100.9 -> 103.1 ms.)
template <bool RELU>
inline bool transitionSets(float* x, size_t rows, int C, int I, const float* lnS, const float* lnO, const half* W1,
                           const half* W2, const float* b1, const float* b2) {
  constexpr int SETS = RELU ? 4 : FT_SWIGLU_SETS;
  static const int sms = [] { int dev, n; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev)); return n; }();
  const size_t nb = (rows + 63) / 64, smem = ftSSmem<128, 4, SETS, RELU>();
  if (!smallSetsCard() || C != 128 || I != 512 || (RELU && !LF_ACC16) || nb > (size_t)sms || !fitsSmem(smem)) return false;
  const half* w1t = transitionW1Tiles<RELU>(W1, C, I, 16);
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((fusedTransitionSK<128, 4, SETS, PT, RELU>), (int)smem); attr = true; }
    fusedTransitionSK<128, 4, SETS, PT, RELU><<<(unsigned)nb, 32 * 4 * SETS, smem, STREAM>>>(x, lnS, lnO, w1t, W2, rows, I, b1, b2));
  return true;
}

// one launch of a given form (the bench's arms; fusedTransitionRaw picks the form)
template <int WARPS, bool RELU = false, int MT = 1, int NC = FT_NC, int NST = 2, int C = 128>
void fusedTransitionAt(float* x, size_t rows, int I, const float* lnScale, const float* lnOffset, const half* W1,
                       const half* W2, const float* b1, const float* b2) {
  constexpr int R = 16 * WARPS * MT;
  size_t smem = (size_t)R * (C + 8) * 2 + NST * ftStage<C, NC, RELU>();
  const half* w1t = transitionW1Tiles<RELU>(W1, C, I, NC);
  WITH_PAIR_T(
    static LF_TLS bool attr = false;
    if (!attr) { smemAttr((fusedTransitionK<C, WARPS, RELU, MT, NC, PT, NST>), (int)smem); attr = true; }
    fusedTransitionK<C, WARPS, RELU, MT, NC, PT, NST><<<(unsigned)((rows + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
      x, lnScale, lnOffset, w1t, W2, rows, I, b1, b2));
}
// x += transition(x) for C = 128, f16 weights, on raw pointers (AlphaFold 2 calls it with RELU and its
// biases); false if the shape is not this kernel's or the device cannot hold its blocks
// whether fusedTransitionRaw has a form for this shape on this device (the two-tile form, else the one-tile at 4 warps)
inline bool fusedTransitionFits(size_t rows, int C, int I) {
  if (C == 64) return (I % 16 == 0) && fitsSmem((size_t)16 * 4 * (64 + 8) * 2 + 2 * ftStage<64, 16, true>());
  if (C != 128 || I % FT_NC) return false;
  if ((rows + 127) / 128 >= MIN_BLOCKS && fitsSmem((size_t)128 * (128 + 8) * 2 + 2 * ftStage<128, 16>())) return true;
  return fitsSmem((size_t)16 * 4 * (128 + 8) * 2 + 2 * ftStage<128>());
}
template <bool RELU = false>
inline bool fusedTransitionRaw(float* x, size_t rows, int C, int I, const float* lnScale, const float* lnOffset,
                               const half* W1, const half* W2, const float* b1 = nullptr, const float* b2 = nullptr) {
  if (!fusedTransitionFits(rows, C, I)) return false;
  if (C == 64) {
    fusedTransitionAt<4, RELU, 1, 16, 2, 64>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
    return true;
  }
  // two 16-row tiles a warp on 4 warps (128-row blocks, 68 KB): 1.14x the 8-warp one-tile form at 1,044
  // tokens (--bench-trans), bit-identical; where it does not fit (a T4) or the input is small, the one-tile forms
  // AF2's (ReLU) on sm_12x: one tile a warp on SIXTEEN warps, 256 rows a block (94 KB), each weight stage spread over
  // twice the rows - an RTX PRO 6000's 1,000-residue pair transition 1.20 -> 0.94 ms a call (--bench-pair: two tiles
  // on 4 warps 1.19, one tile on 8 1.03), bit-identical. AF3's SwiGLU form there is unmeasured and keeps the rule below
  if constexpr (RELU) {
    if (ccMajor() == 12 && (rows + 255) / 256 >= MIN_BLOCKS && fitsSmem((size_t)256 * (128 + 8) * 2 + 2 * ftStage<128, 16, RELU>())) {
      fusedTransitionAt<16, RELU, 1, 16>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
      return true;
    }
  }
  // a part without cp.async (a T4: register-staged, LF_REG_STAGES): ONE weight stage, so two 64-row blocks of the one-tile
  // form fit its 64 KB SM (29 KB each) where every two-stage form held one block - 4 warps an SM
  if (FT_ONE_STAGE && ccMajor() < 8 && (rows + 63) / 64 >= MIN_BLOCKS && fitsSmem((size_t)64 * (128 + 8) * 2 + ftStage<128, 16, RELU>())) {
    fusedTransitionAt<4, RELU, 1, 16, 1>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
    return true;
  }
  if ((rows + 127) / 128 >= MIN_BLOCKS && fitsSmem((size_t)128 * (128 + 8) * 2 + 2 * ftStage<128, 16, RELU>())) {
    static const bool oneTile = [] {
      int dev, perSm = 0; CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
      // ...and where an SM holds ONE block of the two-tile form (59 KB: a GB10's 100 KB an SM), the one-tile form's two
      // (42 KB each): AF3's SwiGLU transition, OpenBind-0 with 1,536 rows on the DGX Spark, trunk 4763 -> 4703 ms at 512
      // tokens and 19072 -> 18713 at 1024, byte-identical (the 16-warp form AF2's ReLU takes on sm_12x: 4734 / 18742)
      const size_t twoTile = (size_t)128 * (128 + 8) * 2 + 2 * ftStage<128, 16>();
      return (size_t)perSm >= 3 * ((size_t)64 * (128 + 8) * 2 + 2 * ftStage<128, 16>()) || (size_t)perSm < 2 * (twoTile + 1024);
    }();
    if (oneTile) fusedTransitionAt<4, RELU, 1, 16>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
    else fusedTransitionAt<4, RELU, 2, 16>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
    return true;
  }
  int warps = (rows + 127) / 128 < MIN_BLOCKS ? 4 : 8;   // a small input: more, smaller blocks
  // no more than the device's shared memory (a T4's 64 KB takes the 4-warp form, or the unfused one)
  auto smemFor = [](int w) { return (size_t)16 * w * (128 + 8) * 2 + 2 * ftStage<128>(); };
  while (warps > 4 && !fitsSmem(smemFor(warps))) warps /= 2;
  if (!fitsSmem(smemFor(warps))) return false;
  if (warps == 4) fusedTransitionAt<4, RELU>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
  else fusedTransitionAt<8, RELU>(x, rows, I, lnScale, lnOffset, W1, W2, b1, b2);
  return true;
}
inline bool fusedTransition(float* x, size_t rows, int C, int I, const std::string& pre) {
  // (64 channels - the MSA's transition: Hopper resident-weight wgmma kernel, else the one-tile 4-warp SwiGLU form)
  if (C == 64 && !PAIR16 && ccMajor() >= 8) {
    if (tr90::run64(x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                    Wh(pre + ".transition1"), Wh(pre + ".transition2"))) return true;
    return fusedTransitionRaw<false>(x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                                     Wh(pre + ".transition1"), Wh(pre + ".transition2"));
  }
  if (C != 128 || I % FT_NC) return false;
  // a B200: the AF3 form on tcgen05 (pair_tc5.cuh)
  if (ptc::transTcRun(PAIR16, x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                      Wh(pre + ".transition1"), Wh(pre + ".transition2"))) return true;
  // a Hopper card: the AF3 form on wgmma and TMA (trans90.cuh)
  if (tr90::run(PAIR16, x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                Wh(pre + ".transition1"), Wh(pre + ".transition2"))) return true;
  // (a small pair: four warp sets - transitionSets)
  if (transitionSets<false>(x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                            Wh(pre + ".transition1"), Wh(pre + ".transition2"), nullptr, nullptr)) return true;
  return fusedTransitionRaw(x, rows, C, I, W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                            Wh(pre + ".transition1"), Wh(pre + ".transition2"));
}
