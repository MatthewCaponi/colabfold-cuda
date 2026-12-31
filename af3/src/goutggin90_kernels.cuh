// goutggin90_kernels.cuh - goutggin90's kernel bodies and device helpers. ONLY goutggin90_tu.cu includes this file.
#pragma once
#include "goutggin90_decl.cuh"
#if LF_GIN90
TR90_DEVI void chainRS128(float (&acc)[64], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  tr90::mmaRS0<0>(acc, af[0], lo, hi);         tr90::mmaRS<32>(acc, af[1], lo, hi);
  tr90::mmaRS<64>(acc, af[2], lo, hi);         tr90::mmaRS<96>(acc, af[3], lo, hi);
  tr90::mmaRS<16384>(acc, af[4], lo, hi);      tr90::mmaRS<16384 + 32>(acc, af[5], lo, hi);
  tr90::mmaRS<16384 + 64>(acc, af[6], lo, hi); tr90::mmaRS<16384 + 96>(acc, af[7], lo, hi);
}
template <int OFF>
TR90_DEVI void mmaRS136_0(float (&d)[64], float (&ab)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
    "wgmma.mma_async.sync.aligned.m64n136k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 0, 1, 1, 0;\n}\n"
    : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
      "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
      "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
      "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
      "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
      "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
      "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
      "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
      "=f"(ab[0]),"=f"(ab[1]),"=f"(ab[2]),"=f"(ab[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
template <int OFF>
TR90_DEVI void mmaRS136(float (&d)[64], float (&ab)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %72, %74;\nmov.b64 ds, {l, %73};\n"
    "wgmma.mma_async.sync.aligned.m64n136k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67}, {%68,%69,%70,%71}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(ab[0]),"+f"(ab[1]),"+f"(ab[2]),"+f"(ab[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
TR90_DEVI void chainRS136(float (&acc)[64], float (&ab)[4], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  mmaRS136_0<0>(acc, ab, af[0], lo, hi);        mmaRS136<32>(acc, ab, af[1], lo, hi);
  mmaRS136<64>(acc, ab, af[2], lo, hi);         mmaRS136<96>(acc, ab, af[3], lo, hi);
  mmaRS136<17408>(acc, ab, af[4], lo, hi);      mmaRS136<17408 + 32>(acc, ab, af[5], lo, hi);
  mmaRS136<17408 + 64>(acc, ab, af[6], lo, hi); mmaRS136<17408 + 96>(acc, ab, af[7], lo, hi);
}
// (#535a/#535b: f16-accumulated WGMMA helpers for goutgGin90K<..., HACC=true> under --approx=2)
template <int OFF, int SD>
TR90_DEVI void ggMmaRS128h(uint32_t (&d)[32], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %36, %38;\nmov.b64 ds, {l, %37};\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
TR90_DEVI void ggChainRS128h(uint32_t (&acc)[32], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  ggMmaRS128h<0, 0>(acc, af[0], lo, hi);         ggMmaRS128h<32, 1>(acc, af[1], lo, hi);
  ggMmaRS128h<64, 1>(acc, af[2], lo, hi);        ggMmaRS128h<96, 1>(acc, af[3], lo, hi);
  ggMmaRS128h<16384, 1>(acc, af[4], lo, hi);     ggMmaRS128h<16384 + 32, 1>(acc, af[5], lo, hi);
  ggMmaRS128h<16384 + 64, 1>(acc, af[6], lo, hi); ggMmaRS128h<16384 + 96, 1>(acc, af[7], lo, hi);
}
template <int OFF, int SD>
TR90_DEVI void ggMmaRS136h(uint32_t (&d)[32], uint32_t (&ab)[2], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 0, 1, 1, 0;\n}\n"
      : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
        "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
        "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
        "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
        "=r"(ab[0]),"=r"(ab[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %38, %40;\nmov.b64 ds, {l, %39};\n"
      "wgmma.mma_async.sync.aligned.m64n136k16.f16.f16.f16 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33}, {%34,%35,%36,%37}, ds, 1, 1, 1, 0;\n}\n"
      : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
        "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
        "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
        "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
        "+r"(ab[0]),"+r"(ab[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
TR90_DEVI void ggFenceR32(uint32_t (&a)[32]) {
  asm volatile("" : "+r"(a[0]),"+r"(a[1]),"+r"(a[2]),"+r"(a[3]),"+r"(a[4]),"+r"(a[5]),"+r"(a[6]),"+r"(a[7]),
                    "+r"(a[8]),"+r"(a[9]),"+r"(a[10]),"+r"(a[11]),"+r"(a[12]),"+r"(a[13]),"+r"(a[14]),"+r"(a[15]),
                    "+r"(a[16]),"+r"(a[17]),"+r"(a[18]),"+r"(a[19]),"+r"(a[20]),"+r"(a[21]),"+r"(a[22]),"+r"(a[23]),
                    "+r"(a[24]),"+r"(a[25]),"+r"(a[26]),"+r"(a[27]),"+r"(a[28]),"+r"(a[29]),"+r"(a[30]),"+r"(a[31]) :: "memory");
}
TR90_DEVI void ggChainRS136h(uint32_t (&acc)[32], uint32_t (&ab)[2], const uint32_t (&af)[8][4], uint64_t dw) {
  const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
  ggMmaRS136h<0, 0>(acc, ab, af[0], lo, hi);         ggMmaRS136h<32, 1>(acc, ab, af[1], lo, hi);
  ggMmaRS136h<64, 1>(acc, ab, af[2], lo, hi);        ggMmaRS136h<96, 1>(acc, ab, af[3], lo, hi);
  ggMmaRS136h<17408, 1>(acc, ab, af[4], lo, hi);     ggMmaRS136h<17408 + 32, 1>(acc, ab, af[5], lo, hi);
  ggMmaRS136h<17408 + 64, 1>(acc, ab, af[6], lo, hi); ggMmaRS136h<17408 + 96, 1>(acc, ab, af[7], lo, hi);
}
#endif

template <bool K8, bool Q8, typename PT, bool SM, bool FOLD, bool DYN, bool GO_E8, bool K136, int RW, bool KVRND, bool HACC, bool QPK16, bool TK, int CF>                                                                       
__global__ void __launch_bounds__(LayGG_<RW>::NTHR, 1) goutgGin90K(const __grid_constant__ PT p) {
#if LF_GIN90
  using namespace tr90;
  // (#1230) CF = 1: the layout switches of a plain-tile launch as literals (200 tokens, 8-bit: trunk -.33 pct; the transposed forms of
  // 400-1,400 tokens and the 16-bit forms gained nothing and keep reading p). Same arithmetic, same bytes; ggCf() is the host's test
  const bool cf_swap = CF ? false : p.swap;
  const bool cf_prePair = CF ? true : p.prePair;
  const bool cf_evenDeal = CF ? true : p.evenDeal;
  const bool cf_tt = CF ? false : p.tt;
  const bool cf_tto = CF ? false : p.tto;
  const bool cf_v8t = CF ? false : p.v8t;
  const bool cf_v8only = CF ? false : p.v8only;
  const bool cf_kv8p = CF ? false : p.kv8p;
  const bool cf_k8tOn = CF ? false : p.k8tOn;
  const bool cf_blk32kOn = CF ? false : p.blk32kOn;
  const bool cf_blk32kOnly = CF ? false : p.blk32kOnly;

  constexpr bool SHARED_P = (!GO_E8 && RW == 3);
  constexpr bool QKV8 = K8 && Q8 && GO_E8 && K136 && HACC && KVRND;
  // Reclaim 50 KB unused FP16-K136 weight space in QKV8 RW==3: give each WG disjoint 16 KB sP, sY, sX inside 231,552 B!
  constexpr bool SEP_X = QKV8 && (RW == 3);
  using L = std::conditional_t<SHARED_P, LayGG3F16, LayGG_<RW>>;
  static_assert(RW == 2 || (K136 && FOLD && (GO_E8 || HACC)), "3-WG goutgGin90K requires K136 + FOLD + (GO_E8 || HACC)");
  constexpr bool EDGE = std::is_same_v<PT, ParamsGGE>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sWout = smem + L::WOUT_O;
  uint8_t* sWg   = smem + L::WG_O;
  uint8_t* sWqkv = smem + L::WQKV_O;
  float*   sQkvSc = reinterpret_cast<float*>(sWqkv + 50176u);
  uint8_t* sPAll  = smem + (SEP_X ? 83968  : (K136 ? L::K136_P_O  : LayGG_<RW>::P_O));
  uint8_t* sXYAll = smem + (SEP_X ? 133120 : (K136 ? L::K136_XY_O : LayGG_<RW>::XY_O));
  half*    sWb   = reinterpret_cast<half*>(smem + LayGG_<RW>::WB_O);
  float*   sGmG  = reinterpret_cast<float*>(smem + LayGG_<RW>::AF_O);
  float*   sBtG  = sGmG + 128;
  float*   sGmQ  = sBtG + 128;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + (K136 ? L::K136_BAR_O : LayGG_<RW>::BAR_O));
  uint64_t* wBar = bars;
  uint64_t* pFull = bars + 1;
  uint64_t* xFull = bars + 1 + L::RW;
  int* sTile = reinterpret_cast<int*>(smem + (K136 ? L::K136_BAR_O : LayGG_<RW>::BAR_O) + (RW == 3 ? 64 : 40));

  const int tid = threadIdx.x, cw = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, q = lane & 3;
  const bool issuer = (wiw == 0 && lane == 0);

  if (tid == 128) {
    barInit(wBar, 1);
    for (int w = 0; w < L::RW; ++w) { barInit(pFull + w, 1); barInit(xFull + w, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if constexpr (GO_E8) {
      barExpect(wBar, QKV8 ? (32768 + 49152) : (32768 + 3 * 32768));
      tma3(su(sWout), &p.mw, wBar, 0, 0);
      tma3(su(sWg),   &p.mwg, wBar, 0, 0);
    } else {
      barExpect(wBar, 5 * 32768);
      tma3(su(sWout), &p.mw, wBar, 0, 0);         tma3(su(sWout) + 16384, &p.mw, wBar, 64, 0);
      tma3(su(sWg),   &p.mwg, wBar, 0, FOLD ? 0 : 384); tma3(su(sWg) + 16384, &p.mwg, wBar, 64, FOLD ? 0 : 384);
    }
    if constexpr (QKV8) {
      tma3(su(sWqkv),          &p.mwqkv, wBar, 0,   0);
      tma3(su(sWqkv) + 16384u, &p.mwqkv, wBar, 0, 128);
      tma3(su(sWqkv) + 32768u, &p.mwqkv, wBar, 0, 256);
    } else if constexpr (K136) {
      tma3(su(sWqkv),          &p.mwqkv, wBar,  0,   0);
      tma3(su(sWqkv) + 16384u, &p.mwqkv, wBar, 64,   0);
      tma3(su(sWqkv) + 32768u, &p.mwqkv, wBar,  0, 128);
      tma3(su(sWqkv) + 50176u, &p.mwqkv, wBar, 64, 128);
      tma3(su(sWqkv) + 67584u, &p.mwqkv, wBar,  0, 256);
      tma3(su(sWqkv) + 83968u, &p.mwqkv, wBar, 64, 256);
    } else {
#pragma unroll
      for (int b = 0; b < 3; ++b) {
        tma3(su(sWqkv) + b * 32768,         &p.mwqkv, wBar,  0, 128 * b);
        tma3(su(sWqkv) + b * 32768 + 16384, &p.mwqkv, wBar, 64, 128 * b);
      }
    }
  }
  if (tid < 64) {
    if constexpr (QKV8) {
      if (tid < 32) {
        const uint4 val = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
        const int h = tid >> 3, v = tid & 7;
        uint8_t* bDst = sWqkv + 49152u;
        const int r0 = 2 * h, r1 = r0 + 1;
        *reinterpret_cast<uint4*>(bDst + (uint32_t)r0 * 128u + (uint32_t)((v ^ r0) << 4)) = val;
        *reinterpret_cast<uint4*>(bDst + (uint32_t)r1 * 128u + (uint32_t)((v ^ r1) << 4)) = val;
      }
      if (tid < 16) sQkvSc[tid] = p.gmQ[tid];
    } else if constexpr (K136) {
      // ChatGPT #304: write each bias head h twice at rows r=2h, 2h+1 under 128B swizzle into B[kc] behind K[kc]
      const uint4 val = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
      const int h = tid >> 4, kc = (tid >> 3) & 1, v = tid & 7;
      uint8_t* bDst = sWqkv + (kc ? 66560u : 49152u);
      const int r0 = 2 * h, r1 = r0 + 1;
      *reinterpret_cast<uint4*>(bDst + (uint32_t)r0 * 128u + (uint32_t)((v ^ r0) << 4)) = val;
      *reinterpret_cast<uint4*>(bDst + (uint32_t)r1 * 128u + (uint32_t)((v ^ r1) << 4)) = val;
    } else {
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      if constexpr (SM) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.wbKm) + tid;
        reinterpret_cast<uint4*>(sWb)[tid] = make_uint4(src[0], src[64], src[128], src[192]);
      } else {
        reinterpret_cast<uint4*>(sWb)[tid] = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
      }
#else
      reinterpret_cast<uint4*>(sWb)[tid] = __ldg(reinterpret_cast<const uint4*>(p.wbKm) + tid);
#endif
    }
  }
  if constexpr (K136) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if constexpr (SM && !FOLD) {
    if (tid < 128) {
      sGmG[tid] = p.gmG[tid];
      sBtG[tid] = p.btG[tid];
      sGmQ[tid] = p.gmQ[tid];
    }
  }
  __syncthreads();
  if (!cf_prePair) { PDL_WAIT(); PDL_TRIGGER(); }

  constexpr bool HACC8  = HACC && (K8 && Q8 && GO_E8 && K136);
  constexpr bool HACC16 = HACC && (!K8 && !Q8 && !GO_E8);
  uint8_t* sP  = sPAll + cw * L::HTILE;
  uint8_t* sXY = sXYAll + cw * L::HTILE;
  const uint32_t sPu = su(sP), sXYu = su(sXY);
  constexpr uint32_t SX_OFF = SEP_X ? 49152u : 0u;
  // (fable, even deal - tin90K's: launches of at most three rounds start warpgroup cw of block b at tile b + cw * grid, block counts differ
  // by at most one; 16-bit form at 200: 17.4 -> 16.1 ms a fold. AF3_GG_EVEN=0 keeps the block-major deal, which longer launches always use.
  // Three rounds, not two, since 12-20: the 16-bit form at 200 is 650 tiles (edge tiles in) on 264 slots = 2.46 rounds, where the
  // block-major deal gave 61 blocks six tiles and 71 blocks four; even, 122 blocks run one warpgroup alone in the third round. Same
  // tiles and arithmetic. GH200 16a2 200 warm trunk R10 136.66 -> 135.63 ms, 190 / 203 -0.9 / -1.2 ms, 216..320 level at 3, 4 or 6)
  constexpr int EVEN_ROUNDS = 3;
  const int stride = (int)gridDim.x * L::RW;
  const int first = (cf_evenDeal && p.tiles <= EVEN_ROUNDS * stride) ? (int)blockIdx.x + cw * (int)gridDim.x : (int)blockIdx.x * L::RW + cw;
  const int nIter = first < p.tiles ? (p.tiles - first + stride - 1) / stride : 0;

  const uint32_t tcDiv = (!EDGE && cf_tto) ? (uint32_t)p.n : (uint32_t)p.tilesRow;
  const uint32_t tcMul = (!GO_E8) ? (0xffffffffu / tcDiv) : 0u;
  auto tileCoordsById = [&](int t, int& ar, int& b0, bool& isEdge) {
    if constexpr (EDGE) {
      if (t < p.bodyTiles) { isEdge = true; ar = t * 4; b0 = p.tilesRow * 64; return; }
      const uint32_t tb = (uint32_t)(t - p.bodyTiles);
      uint32_t q, r;
      if constexpr (!GO_E8) {
        q = __umulhi(tb, tcMul); r = tb - q * tcDiv;
        if (r >= tcDiv) { ++q; r -= tcDiv; }
      } else {
        q = tb / tcDiv; r = tb - q * tcDiv;
      }
      isEdge = false; ar = (int)q; b0 = (int)r * 64; return;
    }
    const uint32_t ut = (uint32_t)t;
    uint32_t q, r;
    if constexpr (!GO_E8) {
      q = __umulhi(ut, tcMul); r = ut - q * tcDiv;
      if (r >= tcDiv) { ++q; r -= tcDiv; }
    } else {
      q = ut / tcDiv; r = ut - q * tcDiv;
    }
    isEdge = false;
    if (cf_tto) { ar = (int)r; b0 = (int)q * 64; }
    else { ar = (int)q; b0 = (int)r * 64; }
  };
  auto tileCoords = [&](int k, int& ar, int& b0, bool& isEdge) {
    tileCoordsById(first + k * stride, ar, b0, isEdge);
  };

  auto issuePId = [&](int t) {
    int ar, b0; bool isEdge;
    tileCoordsById(t, ar, b0, isEdge);
    barExpect(pFull + cw, L::HTILE);
    const CUtensorMap* mpMap = &p.mp;
    if constexpr (EDGE) { if (isEdge) mpMap = &p.mpEdge; }
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
                   :: "r"(sPu + sl * 8192u), "l"(mpMap), "r"(su(pFull + cw)), "r"(64 * sl), "r"(cf_tt ? ar : b0), "r"(cf_tt ? b0 : ar) : "memory");
  };
  auto issueP = [&](int k) { issuePId(first + k * stride); };
  const uint64_t xPol = goutL2Pol(p.xProp), pOutPol = goutPairOutPol(p.pOutProp, p.pOutFrac), qkvPol = goutL2Pol(p.qkvProp);
  auto issueXId = [&](int t) {
    int ar, b0; bool isEdge;
    tileCoordsById(t, ar, b0, isEdge);
    if (p.x8) {
      barExpect(xFull + cw, 8192);
      if constexpr (EDGE) {
        if (isEdge) {
          tma3LoadHint(sXYu + SX_OFF, &p.mxEdge, xFull + cw, 0, b0, ar, xPol);
          return;
        }
      }
      tma3LoadHint(sXYu + SX_OFF, &p.mx, xFull + cw, 0, cf_tt ? ar : ar * p.n + b0, cf_tt ? b0 : 0, xPol);
      return;
    }
    barExpect(xFull + cw, L::HTILE);
    if constexpr (EDGE) {
      if (isEdge) {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl)
          tma3LoadHint(sXYu + SX_OFF + sl * 8192u, &p.mxEdge, xFull + cw, 64 * sl, b0, ar, xPol);
        return;
      }
    }
    tma3LoadHint(sXYu + SX_OFF,         &p.mx, xFull + cw,  0, cf_tt ? ar : ar * p.n + b0, cf_tt ? b0 : 0, xPol);
    tma3LoadHint(sXYu + SX_OFF + 8192u, &p.mx, xFull + cw, 64, cf_tt ? ar : ar * p.n + b0, cf_tt ? b0 : 0, xPol);
  };
  auto issueX = [&](int k) { issueXId(first + k * stride); };

  auto claimTile = [&](int slot) -> int {
    if (issuer) {
      const uint32_t raw = atomicInc(p.dynCtr, (uint32_t)(p.tiles + stride - 1));
      sTile[slot] = (int)raw;
    }
    barSync(1 + cw);
    return sTile[slot];
  };

  int tCur = 0;
  if constexpr (DYN) {
    tCur = claimTile(cw);
    if (issuer && tCur < p.tiles) { issuePId(tCur); if (!cf_prePair && !SHARED_P) issueXId(tCur); }
    if (cf_prePair && tCur >= p.tiles) { PDL_WAIT(); PDL_TRIGGER(); }
  } else {
    if (issuer && nIter > 0) { issueP(0); if (!cf_prePair && !SHARED_P) issueX(0); }
    if (cf_prePair && nIter == 0) { PDL_WAIT(); PDL_TRIGGER(); }
  }
  barWait(wBar, 0);

  const uint64_t dwOut = desc(su(sWout)), dwG = desc(su(sWg));
  const uint64_t dwQ = desc(su(sWqkv));
  const uint64_t dwK = desc(su(sWqkv) + (QKV8 ? 16384u : 32768u));
  const uint64_t dwV = desc(su(sWqkv) + (QKV8 ? 32768u : (K136 ? 67584u : 65536u)));
  const uint64_t dwB = desc(su(sWqkv) + 49152u);
  const uint32_t rl = 16 * wiw + g;
  auto sg = [](float v) { float th; asm("tanh.approx.f32 %0, %1;\n" : "=f"(th) : "f"(0.5f * v)); return fmaf(0.5f, th, 0.5f); };

  uint32_t xr0[16], xr1[16];   // the gathered tile's words, as phase 1b reads them (only 0..7 used when GO_E8 && p.x8)
  auto loadX = [&] {
    if (p.x8) {
      uint32_t e0[8], e1[8];
      ldTile128E8Raw(e0, e1, sXYu, wiw, lane);
      if constexpr (GO_E8) {
#pragma unroll
        for (int c = 0; c < 8; ++c) { xr0[c] = e0[c]; xr1[c] = e1[c]; }
      } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          xr0[2 * c]     = cvtE8Pair(e0[c], 0);
          xr0[2 * c + 1] = cvtE8Pair(e0[c], 1);
          xr1[2 * c]     = cvtE8Pair(e1[c], 0);
          xr1[2 * c + 1] = cvtE8Pair(e1[c], 1);
        }
      }
    } else {
      ldTile128(xr0, xr1, sXYu, wiw, lane);
    }
  };
  const bool pf = (RW == 2) && (p.pf != 0);
  for (int k = 0; DYN ? (tCur < p.tiles) : (k < nIter); ++k) {
    int ar, b0; bool isEdge;
    if constexpr (DYN) tileCoordsById(tCur, ar, b0, isEdge);
    else tileCoords(k, ar, b0, isEdge);
    const int ph = k & 1;

    // ---- Phase 1a: wait for sP, quad-lane LN1(pair) -> af[8][4] -> Wg WGMMA (sX still arriving!)
    barWait(pFull + cw, ph);
    uint32_t af[8][4];
    uint32_t go8[4][4] = {};
    uint32_t x0[16], x1[16];      // (astra e32a628: the pair fragments kept across both products for the residual)
    {
      float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      ldTile128(x0, x1, sPu, wiw, lane);
      if constexpr (SHARED_P) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer && !(cf_prePair && k == 0)) {
          if constexpr (DYN) issueXId(tCur); else issueX(k);
        }
      }
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a0 = zs::lo(x0[nb]), a1 = zs::hi(x0[nb]), b0 = zs::lo(x1[nb]), b1 = zs::hi(x1[nb]);
        s0 += a0 + a1; v0 = fmaf(a0, a0, fmaf(a1, a1, v0));
        s1 += b0 + b1; v1 = fmaf(b0, b0, fmaf(b1, b1, v1));
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      const float i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
      if constexpr (FOLD) {
        const float mi0 = fmaf(-m0, i0, 0.25f), mi1 = fmaf(-m1, i1, 0.25f);
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          if constexpr (GO_E8) {
            const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
            go8[st][2 * hh]     |= e8x2(fmaf(zs::lo(x0[nb]), i0, mi0), fmaf(zs::hi(x0[nb]), i0, mi0)) << sh;
            go8[st][2 * hh + 1] |= e8x2(fmaf(zs::lo(x1[nb]), i1, mi1), fmaf(zs::hi(x1[nb]), i1, mi1)) << sh;
          } else {
            af[nb >> 1][(nb & 1) * 2]     = lnQ16<KVRND && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(x0[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i0), lnM<KVRND && AF3_LNTRIM16_KV>(mi0)), fmaf(zs::hi(x0[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i0), lnM<KVRND && AF3_LNTRIM16_KV>(mi0))));
            af[nb >> 1][(nb & 1) * 2 + 1] = lnQ16<KVRND && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(x1[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i1), lnM<KVRND && AF3_LNTRIM16_KV>(mi1)), fmaf(zs::hi(x1[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i1), lnM<KVRND && AF3_LNTRIM16_KV>(mi1))));
          }
        }
      } else {
      const float mi0 = -m0 * i0, mi1 = -m1 * i1;
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = SM ? *reinterpret_cast<const float2*>(sGmG + 8 * nb + 2 * q) : __ldg(reinterpret_cast<const float2*>(p.gmG + 8 * nb + 2 * q));
        const float2 bt = SM ? *reinterpret_cast<const float2*>(sBtG + 8 * nb + 2 * q) : __ldg(reinterpret_cast<const float2*>(p.btG + 8 * nb + 2 * q));
        af[nb >> 1][(nb & 1) * 2]     = packH(fmaf(fmaf(zs::lo(x0[nb]), i0, mi0), gm.x, bt.x), fmaf(fmaf(zs::hi(x0[nb]), i0, mi0), gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf(fmaf(zs::lo(x1[nb]), i1, mi1), gm.x, bt.x), fmaf(fmaf(zs::hi(x1[nb]), i1, mi1), gm.y, bt.y));
      }
      }
#else
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(sP + (nb >> 3) * 8192 + swz(rl, (uint32_t)((nb & 7) * 16)) + 4 * q);
        x0[nb] = r0[0]; x1[nb] = r0[8 * 128 / 4];
        s0 += zs::lo(x0[nb]) + zs::hi(x0[nb]); s1 += zs::lo(x1[nb]) + zs::hi(x1[nb]);
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = zs::lo(x0[nb]) - m0, b = zs::hi(x0[nb]) - m0, c = zs::lo(x1[nb]) - m1, d = zs::hi(x1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / 128.f) + 1e-5f), i1 = rsqrtf(v1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float2 gm = __ldg(reinterpret_cast<const float2*>(p.gmG + 8 * nb + 2 * q));
        const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btG + 8 * nb + 2 * q));
        af[nb >> 1][(nb & 1) * 2]     = packH(fmaf((zs::lo(x0[nb]) - m0) * i0, gm.x, bt.x), fmaf((zs::hi(x0[nb]) - m0) * i0, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2 + 1] = packH(fmaf((zs::lo(x1[nb]) - m1) * i1, gm.x, bt.x), fmaf((zs::hi(x1[nb]) - m1) * i1, gm.y, bt.y));
      }
#endif
    }
    float accA[HACC16 ? 1 : 64];
    uint32_t accAH[(HACC16 || HACC8) ? 32 : 1];
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(accA, go8, dwG);
    } else if constexpr (HACC16) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      ggChainRS128h(accAH, af, dwG);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      chainRS128(accA, af, dwG);
    }
    wgCommit();
    if (cf_prePair && k == 0) { PDL_WAIT(); PDL_TRIGGER(); if (issuer) { if constexpr (DYN) issueXId(tCur); else issueX(0); } }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    if (pf && k > 0) {
      if constexpr (!GO_E8) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xr0[nb]) : "r"(xr0[nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xr1[nb]) : "r"(xr1[nb]), "r"(0x38003800u));
        }
      }
      // Pin xr0/xr1 before wgWait0 so ptxas finishes loads/scales inside Wg's empty latency window.
      if (GO_E8 && p.x8) {
        asm volatile("" :: "r"(xr0[0]), "r"(xr0[1]), "r"(xr0[2]), "r"(xr0[3]), "r"(xr0[4]), "r"(xr0[5]), "r"(xr0[6]), "r"(xr0[7]),
                           "r"(xr1[0]), "r"(xr1[1]), "r"(xr1[2]), "r"(xr1[3]), "r"(xr1[4]), "r"(xr1[5]), "r"(xr1[6]), "r"(xr1[7]) : "memory");
      } else {
        asm volatile("" :: "r"(xr0[0]), "r"(xr0[1]), "r"(xr0[2]), "r"(xr0[3]), "r"(xr0[4]), "r"(xr0[5]), "r"(xr0[6]), "r"(xr0[7]),
                           "r"(xr0[8]), "r"(xr0[9]), "r"(xr0[10]), "r"(xr0[11]), "r"(xr0[12]), "r"(xr0[13]), "r"(xr0[14]), "r"(xr0[15]),
                           "r"(xr1[0]), "r"(xr1[1]), "r"(xr1[2]), "r"(xr1[3]), "r"(xr1[4]), "r"(xr1[5]), "r"(xr1[6]), "r"(xr1[7]),
                           "r"(xr1[8]), "r"(xr1[9]), "r"(xr1[10]), "r"(xr1[11]), "r"(xr1[12]), "r"(xr1[13]), "r"(xr1[14]), "r"(xr1[15]) : "memory");
      }
    }
#endif
    wgWait0();
    if constexpr (HACC16) ggFenceR32(accAH); else fenceF(accA);
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    // ---- Phase 1b: wait for sX (gathered), gate into af[8][4]/go8[4][4], run Wout WGMMA
    uint32_t th0[GO_E8 ? 16 : 1], th1[GO_E8 ? 16 : 1];
    if constexpr (GO_E8) {
      // Pack + tanh 64 f32 gate accumulators -> 32 f16x2 BEFORE barWait(xFull) (-32 live regs across load).
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const uint32_t ga = packH(accA[4 * nb] * p.e8hg,     accA[4 * nb + 1] * p.e8hg);
        const uint32_t gb = packH(accA[4 * nb + 2] * p.e8hg, accA[4 * nb + 3] * p.e8hg);
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th0[nb]) : "r"(ga));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(th1[nb]) : "r"(gb));
      }
    }
    if (!pf || k == 0) {
      barWait(xFull + cw, ph);
      if constexpr (GO_E8 && RW == 3) {
        // RW == 3 never prefetches (pf == false): load directly into local registers below to minimize live regs.
      } else {
        loadX();
        if constexpr (SHARED_P) {
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
        }
      }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      if constexpr (!GO_E8) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xr0[nb]) : "r"(xr0[nb]), "r"(0x38003800u));
          asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(xr1[nb]) : "r"(xr1[nb]), "r"(0x38003800u));
        }
      }
#endif
    }
    int tNxt = 0;
    if constexpr (DYN) {
      if (pf && k == 0) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
      tNxt = claimTile(L::RW + cw);
      if (pf && issuer) {
        if (k > 0 || tNxt < p.tiles)
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (tNxt < p.tiles) issueXId(tNxt);
      }
    } else if (pf) {
      if (k == 0 && k + 1 < nIter) {                                          // (the buffer free: every warp's words read, and those
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");        // generic reads ordered before the TMA's write - later
        barSync(1 + cw);                                                      // the epilogues' last barrier and the issuer's read
      }                                                                       // wait do both)
      if (issuer) {
        if (k > 0 || k + 1 < nIter)
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (k + 1 < nIter) issueX(k + 1);
      }
    }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) { go8[e][0] = 0u; go8[e][1] = 0u; go8[e][2] = 0u; go8[e][3] = 0u; }
      if (p.x8) {
        uint32_t e0[8], e1[8];
        if constexpr (RW == 3) {
          ldTile128E8Raw(e0, e1, sXYu + SX_OFF, wiw, lane);
          if constexpr (SEP_X) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
        } else {
#pragma unroll
          for (int c = 0; c < 8; ++c) { e0[c] = xr0[c]; e1[c] = xr1[c]; }
        }
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t x0w = cvtE8Pair(e0[nb >> 1], nb & 1);
          const uint32_t x1w = cvtE8Pair(e1[nb >> 1], nb & 1);
          uint32_t outA, outB;
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(x0w), "r"(th0[nb]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(x1w), "r"(th1[nb]));
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh]     |= e8x2h(outA) << sh;
          go8[st][2 * hh + 1] |= e8x2h(outB) << sh;
        }
      } else {
        uint32_t x0l[16], x1l[16];
        if constexpr (RW == 3) {
          ldTile128(x0l, x1l, sXYu + SX_OFF, wiw, lane);
          if constexpr (SEP_X) { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
        } else {
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) { x0l[nb] = xr0[nb]; x1l[nb] = xr1[nb]; }
        }
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          uint32_t outA, outB;
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(x0l[nb]), "r"(th0[nb]));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(x1l[nb]), "r"(th1[nb]));
          const int st = nb >> 2, hh = (nb >> 1) & 1, sh = 16 * (nb & 1);
          go8[st][2 * hh]     |= e8x2h(outA) << sh;
          go8[st][2 * hh + 1] |= e8x2h(outB) << sh;
        }
      }
    } else {
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        uint32_t ga, gb, ta, tb, outA, outB;
        const uint32_t g0 = HACC16 ? accAH[2 * nb]     : packH(accA[4 * nb],     accA[4 * nb + 1]);
        const uint32_t g1 = HACC16 ? accAH[2 * nb + 1] : packH(accA[4 * nb + 2], accA[4 * nb + 3]);
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(ga) : "r"(g0), "r"(0x38003800u));
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(gb) : "r"(g1), "r"(0x38003800u));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(ta) : "r"(ga));
        asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(tb) : "r"(gb));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outA) : "r"(xr0[nb]), "r"(ta));
        asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(outB) : "r"(xr1[nb]), "r"(tb));
        af[nb >> 1][(nb & 1) * 2]     = outA;
        af[nb >> 1][(nb & 1) * 2 + 1] = outB;
      }
    }
#else
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&xr0[nb]));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&xr1[nb]));
      af[nb >> 1][(nb & 1) * 2]     = packH(a.x * sg(accA[4 * nb]),     a.y * sg(accA[4 * nb + 1]));
      af[nb >> 1][(nb & 1) * 2 + 1] = packH(b.x * sg(accA[4 * nb + 2]), b.y * sg(accA[4 * nb + 3]));
    }
#endif
    if constexpr (GO_E8) {
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
      wgFence();
      chainRS128e8(accA, go8, dwOut);
      wgCommit();
      if constexpr (SEP_X) {
        if (k + 1 < nIter) {
          barSync(1 + cw);
          if (issuer) issueX(k + 1);
        }
      }
      wgWait0();
      fenceF(accA);
#pragma unroll
      for (int e = 0; e < 4; ++e) fenceR4(go8[e]);
    } else if constexpr (HACC16) {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      ggChainRS128h(accAH, af, dwOut);
      wgCommit();
      wgWait0();
      ggFenceR32(accAH);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
      wgFence();
      chainRS128(accA, af, dwOut);
      wgCommit();
      wgWait0();
      fenceF(accA);
#pragma unroll
      for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    // ---- Update pair in sP + keep exact bf16-rounded values in p0/p1 for col LN2
    uint32_t p0[16], p1[16];
    float s0 = 0.f, s1 = 0.f, v0 = 0.f, v1 = 0.f;
    uint32_t mnA = 0u, mxA_b = 0u, mnB = 0u, mxB_b = 0u;
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      uint32_t n0, n1;
      if constexpr (GO_E8) {
        n0 = zs::pk(fmaf(accA[4 * nb], p.e8io, zs::lo(x0[nb])),     fmaf(accA[4 * nb + 1], p.e8io, zs::hi(x0[nb])));
        n1 = zs::pk(fmaf(accA[4 * nb + 2], p.e8io, zs::lo(x1[nb])), fmaf(accA[4 * nb + 3], p.e8io, zs::hi(x1[nb])));
      } else if constexpr (HACC16) {
        if constexpr (zs::F16) {
          const __half2 h0 = __hadd2(*reinterpret_cast<const __half2*>(&x0[nb]), *reinterpret_cast<const __half2*>(&accAH[2 * nb]));
          const __half2 h1 = __hadd2(*reinterpret_cast<const __half2*>(&x1[nb]), *reinterpret_cast<const __half2*>(&accAH[2 * nb + 1]));
          n0 = *reinterpret_cast<const uint32_t*>(&h0);
          n1 = *reinterpret_cast<const uint32_t*>(&h1);
        } else {
          const float2 o0 = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb]));
          const float2 o1 = __half22float2(*reinterpret_cast<const __half2*>(&accAH[2 * nb + 1]));
          n0 = zs::pk(zs::lo(x0[nb]) + o0.x, zs::hi(x0[nb]) + o0.y);
          n1 = zs::pk(zs::lo(x1[nb]) + o1.x, zs::hi(x1[nb]) + o1.y);
        }
      } else {
        n0 = zs::pk(zs::lo(x0[nb]) + accA[4 * nb],     zs::hi(x0[nb]) + accA[4 * nb + 1]);
        n1 = zs::pk(zs::lo(x1[nb]) + accA[4 * nb + 2], zs::hi(x1[nb]) + accA[4 * nb + 3]);
      }
      p0[nb] = n0; p1[nb] = n1;
      if constexpr (QKV8) {
        if (nb == 0) { mnA = n0; mxA_b = n0; mnB = n1; mxB_b = n1; }
        else {
          mnA = zs::min2(mnA, n0);
          mxA_b = zs::max2(mxA_b, n0);
          mnB = zs::min2(mnB, n1);
          mxB_b = zs::max2(mxB_b, n1);
        }
      }
      const float a0 = zs::lo(n0), a1 = zs::hi(n0), b0v = zs::lo(n1), b1v = zs::hi(n1);
      s0 += a0 + a1; s1 += b0v + b1v;
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
      v0 = fmaf(a0, a0, fmaf(a1, a1, v0));
      v1 = fmaf(b0v, b0v, fmaf(b1v, b1v, v1));
#endif
    }
    stTile128(sPu, p0, p1, wiw, lane);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (issuer) {
      const CUtensorMap* mpMap = &p.mp;
      if constexpr (EDGE) { if (isEdge) mpMap = &p.mpEdge; }
#pragma unroll
      for (int sl = 0; sl < 2; ++sl)
        tma3StoreHint(mpMap, sPu + sl * 8192u, 64 * sl, cf_tt ? ar : b0, cf_tt ? b0 : ar, pOutPol);
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }

    // ---- Phase 2a: col LN2 straight from bf16-rounded p0/p1 -> af[8][4] + 4-head bias dot (store overlapped behind Q/K!)
    if constexpr (QKV8) {
      auto ggFenceS64 = [](int32_t (&a)[64]) {
#pragma unroll
        for (int i = 0; i < 64; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
      };
      auto ggFenceS4 = [](int32_t (&a)[4]) {
        asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]) :: "memory");
      };
      auto ggPackS8x4 = [](float a, float b, float c, float d, float rS, float mS) -> uint32_t {
        constexpr float MAGIC = 12582912.f;
        const uint32_t u0 = __float_as_uint(fmaf(a, rS, mS) + MAGIC);
        const uint32_t u1 = __float_as_uint(fmaf(b, rS, mS) + MAGIC);
        const uint32_t u2 = __float_as_uint(fmaf(c, rS, mS) + MAGIC);
        const uint32_t u3 = __float_as_uint(fmaf(d, rS, mS) + MAGIC);
        return __byte_perm(__byte_perm(u0, u1, 0x0040u), __byte_perm(u2, u3, 0x0040u), 0x5410u);
      };
      auto ggMmaS8_128 = [](auto offTag, auto sdTag, int32_t (&d)[64], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
        constexpr int OFF = decltype(offTag)::value;
        constexpr int SD = decltype(sdTag)::value;
        if constexpr (SD == 0) {
          asm volatile(
            "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
            "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
            "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
            "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 0;\n}\n"
            : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3]),"=r"(d[4]),"=r"(d[5]),"=r"(d[6]),"=r"(d[7]),
              "=r"(d[8]),"=r"(d[9]),"=r"(d[10]),"=r"(d[11]),"=r"(d[12]),"=r"(d[13]),"=r"(d[14]),"=r"(d[15]),
              "=r"(d[16]),"=r"(d[17]),"=r"(d[18]),"=r"(d[19]),"=r"(d[20]),"=r"(d[21]),"=r"(d[22]),"=r"(d[23]),
              "=r"(d[24]),"=r"(d[25]),"=r"(d[26]),"=r"(d[27]),"=r"(d[28]),"=r"(d[29]),"=r"(d[30]),"=r"(d[31]),
              "=r"(d[32]),"=r"(d[33]),"=r"(d[34]),"=r"(d[35]),"=r"(d[36]),"=r"(d[37]),"=r"(d[38]),"=r"(d[39]),
              "=r"(d[40]),"=r"(d[41]),"=r"(d[42]),"=r"(d[43]),"=r"(d[44]),"=r"(d[45]),"=r"(d[46]),"=r"(d[47]),
              "=r"(d[48]),"=r"(d[49]),"=r"(d[50]),"=r"(d[51]),"=r"(d[52]),"=r"(d[53]),"=r"(d[54]),"=r"(d[55]),
              "=r"(d[56]),"=r"(d[57]),"=r"(d[58]),"=r"(d[59]),"=r"(d[60]),"=r"(d[61]),"=r"(d[62]),"=r"(d[63])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
        } else {
          asm volatile(
            "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %68, %70;\nmov.b64 ds, {l, %69};\n"
            "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
            "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
            "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
            "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, ds, 1;\n}\n"
            : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
              "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
              "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
              "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
              "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
              "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
              "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
              "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
        }
      };
      auto ggChainS8_128 = [&](int32_t (&acc)[64], const uint32_t (&a8)[4][4], uint64_t dw) {
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        ggMmaS8_128(std::integral_constant<int, 0>{},  std::integral_constant<int, 0>{}, acc, a8[0], lo, hi);
        ggMmaS8_128(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, acc, a8[1], lo, hi);
        ggMmaS8_128(std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, acc, a8[2], lo, hi);
        ggMmaS8_128(std::integral_constant<int, 96>{}, std::integral_constant<int, 1>{}, acc, a8[3], lo, hi);
      };
      auto ggMmaS8_8 = [](auto offTag, auto sdTag, int32_t (&d)[4], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
        constexpr int OFF = decltype(offTag)::value;
        constexpr int SD = decltype(sdTag)::value;
        if constexpr (SD == 0) {
          asm volatile(
            "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
            "wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.s8 {%0,%1,%2,%3}, {%4,%5,%6,%7}, ds, 0;\n}\n"
            : "=r"(d[0]),"=r"(d[1]),"=r"(d[2]),"=r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
        } else {
          asm volatile(
            "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %8, %10;\nmov.b64 ds, {l, %9};\n"
            "wgmma.mma_async.sync.aligned.m64n8k32.s32.s8.s8 {%0,%1,%2,%3}, {%4,%5,%6,%7}, ds, 1;\n}\n"
            : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
        }
      };
      auto ggChainS8_8 = [&](int32_t (&acc)[4], const uint32_t (&a8)[4][4], uint64_t dw) {
        const uint32_t lo = (uint32_t)dw, hi = (uint32_t)(dw >> 32);
        ggMmaS8_8(std::integral_constant<int, 0>{},  std::integral_constant<int, 0>{}, acc, a8[0], lo, hi);
        ggMmaS8_8(std::integral_constant<int, 32>{}, std::integral_constant<int, 1>{}, acc, a8[1], lo, hi);
        ggMmaS8_8(std::integral_constant<int, 64>{}, std::integral_constant<int, 1>{}, acc, a8[2], lo, hi);
        ggMmaS8_8(std::integral_constant<int, 96>{}, std::integral_constant<int, 1>{}, acc, a8[3], lo, hi);
      };
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      const float i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float mi0 = fmaf(-m0, i0, 0.25f), mi1 = fmaf(-m1, i1, 0.25f);
      float xMinA = fminf(zs::lo(mnA), zs::hi(mnA)), xMaxA = fmaxf(zs::lo(mxA_b), zs::hi(mxA_b));
      float xMinB = fminf(zs::lo(mnB), zs::hi(mnB)), xMaxB = fmaxf(zs::lo(mxB_b), zs::hi(mxB_b));
      xMinA = fminf(xMinA, __shfl_xor_sync(~0u, xMinA, 1)); xMinA = fminf(xMinA, __shfl_xor_sync(~0u, xMinA, 2));
      xMaxA = fmaxf(xMaxA, __shfl_xor_sync(~0u, xMaxA, 1)); xMaxA = fmaxf(xMaxA, __shfl_xor_sync(~0u, xMaxA, 2));
      xMinB = fminf(xMinB, __shfl_xor_sync(~0u, xMinB, 1)); xMinB = fminf(xMinB, __shfl_xor_sync(~0u, xMinB, 2));
      xMaxB = fmaxf(xMaxB, __shfl_xor_sync(~0u, xMaxB, 1)); xMaxB = fmaxf(xMaxB, __shfl_xor_sync(~0u, xMaxB, 2));
      // (Alex Naka / ChatGPT / Gemini: guard equal-extrema constant BF16 rows so 0.25 -> +127 without +128 -> -128 wrap)
      const bool eqA = (xMinA == xMaxA), eqB = (xMinB == xMaxB);
      const float mxA = eqA ? 0.25f : fmaxf(fmaxf(fabsf(fmaf(xMaxA, i0, mi0)), fabsf(fmaf(xMinA, i0, mi0))), 1e-6f);
      const float mxB = eqB ? 0.25f : fmaxf(fmaxf(fabsf(fmaf(xMaxB, i1, mi1)), fabsf(fmaf(xMinB, i1, mi1))), 1e-6f);
      const float scA = 127.f / mxA, scB = 127.f / mxB;
      const float invA = mxA * (1.f / 127.f), invB = mxB * (1.f / 127.f);
      if (p.kvrnd8 && q == 0 && p.pvOvf) {
        const bool liveA = (EDGE && isEdge) ? (ar + (rl >> 4) < p.n && b0 + (rl & 15) < p.n) : (b0 + rl < p.n);
        const bool liveB = (EDGE && isEdge) ? (ar + ((rl + 8) >> 4) < p.n && b0 + ((rl + 8) & 15) < p.n) : (b0 + rl + 8 < p.n);
        if ((liveA && (!isfinite(s0) || !isfinite(v0) || !isfinite(invA))) ||
            (liveB && (!isfinite(s1) || !isfinite(v1) || !isfinite(invB))))
          atomicExch(p.pvOvf, 1u);
      }
      const float rAs = eqA ? 0.f : (i0 * scA), mAs = eqA ? 127.f : (mi0 * scA);
      const float rBs = eqB ? 0.f : (i1 * scB), mBs = eqB ? 127.f : (mi1 * scB);
      uint32_t ax8[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        ax8[j][0] = ggPackS8x4(zs::lo(p0[4 * j]),     zs::hi(p0[4 * j]),     zs::lo(p0[4 * j + 1]), zs::hi(p0[4 * j + 1]), rAs, mAs);
        ax8[j][1] = ggPackS8x4(zs::lo(p1[4 * j]),     zs::hi(p1[4 * j]),     zs::lo(p1[4 * j + 1]), zs::hi(p1[4 * j + 1]), rBs, mBs);
        ax8[j][2] = ggPackS8x4(zs::lo(p0[4 * j + 2]), zs::hi(p0[4 * j + 2]), zs::lo(p0[4 * j + 3]), zs::hi(p0[4 * j + 3]), rAs, mAs);
        ax8[j][3] = ggPackS8x4(zs::lo(p1[4 * j + 2]), zs::hi(p1[4 * j + 2]), zs::lo(p1[4 * j + 3]), zs::hi(p1[4 * j + 3]), rBs, mBs);
        fenceR4(ax8[j]);
      }
      auto epiStoreS8 = [&](auto blkTag, int32_t (&acc)[64], bool needWait, bool startNextP) {
        constexpr int blk = decltype(blkTag)::value;
        ggFenceS64(acc);
        uint8_t* Ys = (blk == 1) ? (sXY + 8192) : sXY;
        if (needWait) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + cw);
        }
        if constexpr (blk == 0 || blk == 1) {
          const uint8_t kr = p.kvrnd8;
          const float krSc = (kr == 0u || (blk == 1 && kr == 6u)) ? 1.f
                             : (blk == 0) ? (kr == 4u || kr == 5u ? 1.045f : 1.14f)
                                          : (kr == 3u ? 1.14f : 1.045f);
          const uint16_t krMask = (kr == 0u || (blk == 1 && kr == 6u)) ? (uint16_t)0xffffu
                                  : (blk == 0) ? (kr == 4u || kr == 5u ? (uint16_t)0xfefeu : (uint16_t)0xfcfcu)
                                             : (kr == 3u ? (uint16_t)0xfcfcu : (uint16_t)0xfefeu);
          const float mSc = ((blk == 1) ? 4.f : p.q8s) * krSc;
          const float sA0 = invA * (sQkvSc[4 * blk + 0] * mSc), sB0 = invB * (sQkvSc[4 * blk + 0] * mSc);
          const float sA1 = invA * (sQkvSc[4 * blk + 1] * mSc), sB1 = invB * (sQkvSc[4 * blk + 1] * mSc);
          const float sA2 = invA * (sQkvSc[4 * blk + 2] * mSc), sB2 = invB * (sQkvSc[4 * blk + 2] * mSc);
          const float sA3 = invA * (sQkvSc[4 * blk + 3] * mSc), sB3 = invB * (sQkvSc[4 * blk + 3] * mSc);
          const uint32_t sw = (uint32_t)(rl & 7);
          const bool pkQ = (blk == 0) && p.qPk;
          const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
          const bool k8t = (blk == 1) && cf_v8t && cf_k8tOn && !(EDGE && isEdge), skipOld = k8t && cf_v8only;
          if (!skipOld) {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
              const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
              const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                       : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
              uint16_t e0, e1;
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"((float)acc[4 * nb] * sA),     "f"((float)acc[4 * nb + 1] * sA));
              asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"((float)acc[4 * nb + 2] * sB), "f"((float)acc[4 * nb + 3] * sB));
              e0 &= krMask; e1 &= krMask;
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer && !skipOld) {
            if constexpr (EDGE) {
              if (isEdge) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (ar + r < p.n)
                    tma3StoreHint(&p.mo8Edge, su(Ys) + (uint32_t)(r * 2048), 256 * blk, ar + r, b0, qkvPol);
                }
              } else {
                if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                           :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
                else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              }
            } else {
              if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            if constexpr (DYN) {
              if (startNextP && tNxt < p.tiles) {
                asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                issuePId(tNxt);
              }
            } else if (startNextP && k + 1 < nIter) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issueP(k + 1);
            }
          }
          if (issuer && skipOld) asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if (k8t) {
            if (!skipOld) {
              barSync(1 + cw);
              if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
              barSync(1 + cw);
            }
            const int tkSlot = (TK && (cf_kv8p && p.tkTileSlot)) ? p.tkTileSlot[b0 / 64] : -1000000;
            if (tkSlot >= 0 && p.tkG == 8) {
              const uint32_t sw8 = (uint32_t)(tkSlot & 1) << 4;
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
                const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
                float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                float b0v = (float)acc[4 * nb + 2] * sB, b1v = (float)acc[4 * nb + 3] * sB;
                a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
                a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
                b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8); b0v += __shfl_xor_sync(~0u, b0v, 16);
                b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8); b1v += __shfl_xor_sync(~0u, b1v, 16);
                if ((lane & 28) == 0) {
                  uint16_t e0, e1;
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(a0 * 0.125f), "f"(a1 * 0.125f));
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(b0v * 0.125f), "f"(b1v * 0.125f));
                  e0 &= krMask; e1 &= krMask;
                  const uint32_t baseH = (uint32_t)(nb >> 2) * 256u + ((((uint32_t)(nb & 3) << 3) + 2u * q) ^ sw8);
                  *reinterpret_cast<uint16_t*>(Ys + baseH + (uint32_t)wiw * 32u)       = e0;
                  *reinterpret_cast<uint16_t*>(Ys + baseH + (uint32_t)(4 + wiw) * 32u) = e1;
                }
              }
              barSync(1 + cw);
              {
                const int tw = tid & 127, hh = tw >> 5, sub = tw & 31;
                const uint2 v8 = reinterpret_cast<const uint2*>(Ys)[tw];
                const int z = (ar >> 2) * p.tkTilesM + (tkSlot >> 3), r = ar & 3, kChunk = (tkSlot >> 1) & 3;
                const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                    + (size_t)r * 2048u + (size_t)kChunk * 512u
                                    + (size_t)(sub >= 16 ? 256 : 0) + (size_t)(tkSlot & 1) * 128u + (size_t)(sub & 15) * 8u;
                *reinterpret_cast<uint2*>(p.tkKvDst + dstOff) = v8;
              }
              barSync(1 + cw);
            } else if (tkSlot >= 0) {
              const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
              const uint32_t swLo = (((uint32_t)kLo >> 2) & 1u) << 4;
              const uint32_t swHi = (((uint32_t)kHi >> 2) & 1u) << 4;
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
                const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
                float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                float b0v = (float)acc[4 * nb + 2] * sB, b1v = (float)acc[4 * nb + 3] * sB;
                a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
                a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
                b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8);
                b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8);
                if ((lane & 12) == 0) {
                  uint16_t e0, e1;
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"(a0 * 0.25f), "f"(a1 * 0.25f));
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"(b0v * 0.25f), "f"(b1v * 0.25f));
                  e0 &= krMask; e1 &= krMask;
                  const uint32_t baseH = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 3) + 2u * q;
                  *reinterpret_cast<uint16_t*>(Ys + (uint32_t)kLo * 32u + (baseH ^ swLo)) = e0;
                  *reinterpret_cast<uint16_t*>(Ys + (uint32_t)kHi * 32u + (baseH ^ swHi)) = e1;
                }
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + cw);
              if (issuer) {
                const int z = (ar >> 2) * p.tkTilesM + (tkSlot >> 2), r = ar & 3;
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mtkK), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r + (tkSlot & 3)), "r"(0) : "memory");
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
            } else {
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
                const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
                const uint32_t off = ((uint32_t)(nb >> 2) * 2048u + ((uint32_t)(nb & 3) << 3) + 2u * q) ^ (((uint32_t)(rl >> 2) & 1u) << 4);
                uint16_t e0, e1;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e0) : "f"((float)acc[4 * nb] * sA),     "f"((float)acc[4 * nb + 1] * sA));
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e1) : "f"((float)acc[4 * nb + 2] * sB), "f"((float)acc[4 * nb + 3] * sB));
                e0 &= krMask; e1 &= krMask;
                *reinterpret_cast<uint16_t*>(Ys + rl * 32 + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 32 + off) = e1;
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + cw);
              if (issuer) {
                if (cf_kv8p) {
                  const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : (b0 / 64);
                  const int z = (ar >> 2) * p.k8tT + tOut, r = ar & 3;
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
                } else {
                  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0), "r"(4 * ((b0) / 64) + ((ar) & 3)), "r"((ar) & ~3) : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
              if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitK8(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
            }
          }
        } else {
          // blk == 2 (V): v8Direct 1-PRMT 0x5140 + stmatrix.x4.trans; else f16 V fallback
          const bool v8Direct = !EDGE && (cf_v8t && cf_v8only);
          if (v8Direct) {
            const uint8_t kr = p.kvrnd8;
            const float vSc = 0.0625f * ((kr == 0u) ? 1.f : (kr == 1u || kr == 5u ? 1.33f : 1.14f));
            const uint32_t vMask = (kr == 0u) ? 0xffffffffu : (kr == 1u || kr == 5u ? 0xf8f8f8f8u : 0xfcfcfcfcu);
            const uint32_t ysA = su(Ys);
            const int tkSlot = (TK && (cf_kv8p && p.tkTileSlot)) ? p.tkTileSlot[b0 / 64] : -1000000;
            if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
              for (int grp = 0; grp < 4; ++grp) {
                const float sA = invA * (sQkvSc[8 + grp] * vSc);
                const float sB = invB * (sQkvSc[8 + grp] * vSc);
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                  const int nb = 4 * grp + ii;
                  float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                  float b0v = (float)acc[4 * nb + 2] * sB, b1v = (float)acc[4 * nb + 3] * sB;
                  a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
                  a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
                  b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8); b0v += __shfl_xor_sync(~0u, b0v, 16);
                  b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8); b1v += __shfl_xor_sync(~0u, b1v, 16);
                  if ((lane & 28) == 0) {
                    uint16_t eA, eB;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"(a0 * 0.125f), "f"(a1 * 0.125f));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"(b0v * 0.125f), "f"(b1v * 0.125f));
                    const uint32_t pair = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                    const int d0 = (ii << 3) + (q << 1);
                    *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0) * 8 + 2 * wiw)     = (uint16_t)(pair & 0xffffu);
                    *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0 + 1) * 8 + 2 * wiw) = (uint16_t)(pair >> 16);
                  }
                }
              }
              barSync(1 + cw);
              {
                const int tw = tid & 127, hh = tw >> 5, dd = tw & 31;
                const uint2 v8 = reinterpret_cast<const uint2*>(Ys)[tw];
                const int z = (ar >> 2) * p.tkTilesM + (tkSlot >> 3), r = ar & 3, kChunk = (tkSlot >> 1) & 3;
                const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                    + 8192u + (size_t)(dd >> 3) * 2048u + (size_t)r * 512u + (size_t)(dd & 7) * 64u
                                    + (size_t)((kChunk ^ ((dd >> 1) & 3)) << 4) + (size_t)(tkSlot & 1) * 8u;
                *reinterpret_cast<uint2*>(p.tkKvDst + dstOff) = v8;
              }
              barSync(1 + cw);
            } else if (tkSlot >= 0) {
              const int kLo = 2 * wiw + (lane >> 4);
#pragma unroll
              for (int grp = 0; grp < 4; ++grp) {
                const float sA = invA * (sQkvSc[8 + grp] * vSc);
                const float sB = invB * (sQkvSc[8 + grp] * vSc);
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                  const int nb = 4 * grp + ii;
                  float a0 = (float)acc[4 * nb] * sA,     a1 = (float)acc[4 * nb + 1] * sA;
                  float b0v = (float)acc[4 * nb + 2] * sB, b1v = (float)acc[4 * nb + 3] * sB;
                  a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
                  a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
                  b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8);
                  b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8);
                  if ((lane & 12) == 0) {
                    uint16_t eA, eB;
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"(a0 * 0.25f), "f"(a1 * 0.25f));
                    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"(b0v * 0.25f), "f"(b1v * 0.25f));
                    const uint32_t pair = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                    const int d0 = (ii << 3) + (q << 1);
                    *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0) * 16 + 2 * kLo)     = (uint16_t)(pair & 0xffffu);
                    *reinterpret_cast<uint16_t*>(Ys + (grp * 32 + d0 + 1) * 16 + 2 * kLo) = (uint16_t)(pair >> 16);
                  }
                }
              }
              barSync(1 + cw);
              {
                const int tw = tid & 127, hh = tw >> 5, dd = tw & 31;
                const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
                const int z = (ar >> 2) * p.tkTilesM + (tkSlot >> 2), r = ar & 3, kChunk = tkSlot & 3;
                const size_t dstOff = ((size_t)hh * (size_t)p.tkRg4 * (size_t)p.tkTilesM + (size_t)z) * 16384u
                                    + 8192u + (size_t)(dd >> 3) * 2048u + (size_t)r * 512u + (size_t)(dd & 7) * 64u
                                    + (size_t)((kChunk ^ ((dd >> 1) & 3)) << 4);
                *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
              }
              barSync(1 + cw);
            } else {
#pragma unroll
              for (int grp = 0; grp < 4; ++grp) {
                const float sA = invA * (sQkvSc[8 + grp] * vSc);
                const float sB = invB * (sQkvSc[8 + grp] * vSc);
                uint32_t rg[4];
#pragma unroll
                for (int ii = 0; ii < 4; ++ii) {
                  const int nb = 4 * grp + ii;
                  uint16_t eA, eB;
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eA) : "f"((float)acc[4 * nb] * sA),     "f"((float)acc[4 * nb + 1] * sA));
                  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(eB) : "f"((float)acc[4 * nb + 2] * sB), "f"((float)acc[4 * nb + 3] * sB));
                  rg[ii] = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u) & vMask;
                }
                const uint32_t c = (uint32_t)(32 * grp + lane);
                asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                             :: "r"(ysA + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + cw);
              if (issuer) {
                if (cf_kv8p) {
                  const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : (b0 / 64);
                  const int z = (ar >> 2) * p.k8tT + tOut, r = ar & 3;
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
                } else {
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
              if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitV8T(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
            }
          } else {
            const float vMult = p.vs;
            const float sA0 = invA * (sQkvSc[8] * vMult),  sB0 = invB * (sQkvSc[8] * vMult);
            const float sA1 = invA * (sQkvSc[9] * vMult),  sB1 = invB * (sQkvSc[9] * vMult);
            const float sA2 = invA * (sQkvSc[10] * vMult), sB2 = invB * (sQkvSc[10] * vMult);
            const float sA3 = invA * (sQkvSc[11] * vMult), sB3 = invB * (sQkvSc[11] * vMult);
            uint32_t e0[16], e1[16];
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float sA = (nb < 4) ? sA0 : (nb < 8) ? sA1 : (nb < 12) ? sA2 : sA3;
              const float sB = (nb < 4) ? sB0 : (nb < 8) ? sB1 : (nb < 12) ? sB2 : sB3;
              e0[nb] = packH((float)acc[4 * nb] * sA,     (float)acc[4 * nb + 1] * sA);
              e1[nb] = packH((float)acc[4 * nb + 2] * sB, (float)acc[4 * nb + 3] * sB);
            }
            stTile128(su(Ys), e0, e1, wiw, lane);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              if constexpr (EDGE) {
                if (isEdge) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) {
                    if (ar + r < p.n) {
                      tma3StoreHint(&p.moEdge, su(Ys) + (uint32_t)(r * 2048),         256, ar + r, b0, qkvPol);
                      tma3StoreHint(&p.moEdge, su(Ys) + 8192u + (uint32_t)(r * 2048), 320, ar + r, b0, qkvPol);
                    }
                  }
                } else {
                  tma3StoreHint(&p.mo, su(Ys),         256, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                  tma3StoreHint(&p.mo, su(Ys) + 8192u, 320, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                }
              } else {
                tma3StoreHint(&p.mo, su(Ys),         256, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                tma3StoreHint(&p.mo, su(Ys) + 8192u, 320, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          }
        }
      };
      int32_t abS[4];
      if constexpr (RW == 3) {
        int32_t accS[64];
        wgFence();
        ggChainS8_128(accS, ax8, dwQ); wgCommit();
        if constexpr (SEP_X) {
          if (issuer) {
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            if (k + 1 < nIter) issueP(k + 1);
          }
          barSync(1 + cw);
        }
        wgWait0();
        epiStoreS8(std::integral_constant<int, 0>{}, accS, false, !SEP_X);
        wgFence();
        ggChainS8_128(accS, ax8, dwK); wgCommit();
        wgWait0();
        epiStoreS8(std::integral_constant<int, 1>{}, accS, false, false);
        wgFence();
        ggChainS8_128(accS, ax8, dwV); wgCommit();
        ggChainS8_8(abS, ax8, dwB); wgCommit();
        wgWait1();
        epiStoreS8(std::integral_constant<int, 2>{}, accS, true, false);
        wgWait0();
      } else {
        int32_t accSA[64], accSB[64];
        wgFence();
        ggChainS8_128(accSA, ax8, dwQ); wgCommit();
        ggChainS8_128(accSB, ax8, dwK); wgCommit();
        if (pf && (DYN ? (tNxt < p.tiles) : (k + 1 < nIter))) {
          barWait(xFull + cw, (k + 1) & 1);
          loadX();
          barSync(1 + cw);
        }
        wgWait1();
        epiStoreS8(std::integral_constant<int, 0>{}, accSA, false, true);
        wgFence();
        ggChainS8_128(accSA, ax8, dwV); wgCommit();
        wgWait1();
        epiStoreS8(std::integral_constant<int, 1>{}, accSB, false, false);
        wgFence();
        ggChainS8_8(abS, ax8, dwB); wgCommit();
        wgWait1();
        epiStoreS8(std::integral_constant<int, 2>{}, accSA, true, false);
        wgWait0();
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) fenceR4(ax8[j]);
      ggFenceS4(abS);
      {
        const float bSc = sQkvSc[12 + q] * LOG2E;
        const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
        const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
        const int bbB  = bbA + 8;
        if (rowA < p.n) {
          if (bbA < p.n) {
            const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
            p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half((float)abS[0] * (invA * bSc));
          }
          if (bbB < p.n) {
            const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
            p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half((float)abS[2] * (invB * bSc));
          }
        }
      }
    } else {
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    uint32_t bA2[4] = {}, bB2[4] = {};
    {
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
      const float i0 = rsqrtf(fmaxf(fmaf(-m0, m0, v0 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float i1 = rsqrtf(fmaxf(fmaf(-m1, m1, v1 * (1.f / 128.f)), 0.f) + 1e-5f);
      const float mi0 = FOLD ? fmaf(-m0, i0, 0.25f) : (-m0 * i0), mi1 = FOLD ? fmaf(-m1, i1, 0.25f) : (-m1 * i1);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = 8 * nb + 2 * q;
        uint32_t h0, h1;
        if constexpr (FOLD) {
          h0 = lnQ16<KVRND && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(p0[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i0), lnM<KVRND && AF3_LNTRIM16_KV>(mi0)), fmaf(zs::hi(p0[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i0), lnM<KVRND && AF3_LNTRIM16_KV>(mi0))));
          h1 = lnQ16<KVRND && AF3_LNTRIM16_KV>(packH(fmaf(zs::lo(p1[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i1), lnM<KVRND && AF3_LNTRIM16_KV>(mi1)), fmaf(zs::hi(p1[nb]), lnR<KVRND && AF3_LNTRIM16_KV>(i1), lnM<KVRND && AF3_LNTRIM16_KV>(mi1))));
        } else {
          const float2 gm = SM ? *reinterpret_cast<const float2*>(sGmQ + c) : __ldg(reinterpret_cast<const float2*>(p.gmQ + c));
          const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btQ + c));
          h0 = packH(fmaf(fmaf(zs::lo(p0[nb]), i0, mi0), gm.x, bt.x), fmaf(fmaf(zs::hi(p0[nb]), i0, mi0), gm.y, bt.y));
          h1 = packH(fmaf(fmaf(zs::lo(p1[nb]), i1, mi1), gm.x, bt.x), fmaf(fmaf(zs::hi(p1[nb]), i1, mi1), gm.y, bt.y));
        }
        af[nb >> 1][(nb & 1) * 2]     = h0;
        af[nb >> 1][(nb & 1) * 2 + 1] = h1;
        if constexpr (!K136) {
          if constexpr (SM) {
            const uint4 wv = reinterpret_cast<const uint4*>(sWb)[c >> 1];
            const uint32_t ws[4] = { wv.x, wv.y, wv.z, wv.w };
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bA2[h]) : "r"(h0), "r"(ws[h]));
              asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bB2[h]) : "r"(h1), "r"(ws[h]));
            }
          } else {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
              const uint32_t w2 = *reinterpret_cast<const uint32_t*>(sWb + h * 128 + c);
              asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bA2[h]) : "r"(h0), "r"(w2));
              asm("fma.rn.f16x2 %0, %1, %2, %0;\n" : "+r"(bB2[h]) : "r"(h1), "r"(w2));
            }
          }
        }
      }
    }
#else
    {
      s0 += __shfl_xor_sync(0xffffffffu, s0, 1); s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 1); s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
      const float m0 = s0 * (1.f / 128.f), m1 = s1 * (1.f / 128.f);
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const float a = zs::lo(p0[nb]) - m0, b = zs::hi(p0[nb]) - m0, c = zs::lo(p1[nb]) - m1, d = zs::hi(p1[nb]) - m1;
        v0 = fmaf(a, a, v0); v0 = fmaf(b, b, v0); v1 = fmaf(c, c, v1); v1 = fmaf(d, d, v1);
      }
      v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
      v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
      const float i0 = rsqrtf(v0 * (1.f / 128.f) + 1e-5f), i1 = rsqrtf(v1 * (1.f / 128.f) + 1e-5f);
      float bA[4] = {}, bB[4] = {};
#pragma unroll
      for (int nb = 0; nb < 16; ++nb) {
        const int c = 8 * nb + 2 * q;
        const float2 gm = __ldg(reinterpret_cast<const float2*>(p.gmQ + c));
        const float2 bt = __ldg(reinterpret_cast<const float2*>(p.btQ + c));
        const uint32_t h0 = packH(fmaf((zs::lo(p0[nb]) - m0) * i0, gm.x, bt.x), fmaf((zs::hi(p0[nb]) - m0) * i0, gm.y, bt.y));
        const uint32_t h1 = packH(fmaf((zs::lo(p1[nb]) - m1) * i1, gm.x, bt.x), fmaf((zs::hi(p1[nb]) - m1) * i1, gm.y, bt.y));
        af[nb >> 1][(nb & 1) * 2]     = h0;
        af[nb >> 1][(nb & 1) * 2 + 1] = h1;
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const float2 w = __half22float2(*reinterpret_cast<const __half2*>(sWb + h * 128 + c));
          bA[h] = fmaf(f0.x, w.x, fmaf(f0.y, w.y, bA[h]));
          bB[h] = fmaf(f1.x, w.x, fmaf(f1.y, w.y, bB[h]));
        }
      }
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        bA[h] += __shfl_xor_sync(0xffffffffu, bA[h], 1); bA[h] += __shfl_xor_sync(0xffffffffu, bA[h], 2);
        bB[h] += __shfl_xor_sync(0xffffffffu, bB[h], 1); bB[h] += __shfl_xor_sync(0xffffffffu, bB[h], 2);
      }
      const float myA = (q == 0) ? bA[0] : (q == 1) ? bA[1] : (q == 2) ? bA[2] : bA[3];
      const float myB = (q == 0) ? bB[0] : (q == 1) ? bB[1] : (q == 2) ? bB[2] : bB[3];
      const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
      const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
      const int bbB  = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myA);
        }
        if (bbB < p.n) {
          const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myB);
        }
      }
    }
#endif

    // ---- Phase 2b: col Q, K, V WGMMAs, 3D TMA transposed scatter into col qkvgOut
    constexpr bool HACC_QKV = HACC8 || HACC16;
    float ab[HACC_QKV ? 1 : 4];
    float accB[(!HACC_QKV && RW == 2) ? 64 : 1];
    uint32_t accBH[HACC_QKV ? 32 : 1], abH[HACC_QKV ? 2 : 1];
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    wgFence();
    if constexpr (HACC_QKV) {
      ggChainRS128h(accAH, af, dwQ); wgCommit();
      if constexpr (K136) { ggChainRS136h(accBH, abH, af, dwK); wgCommit(); }
      else                { ggChainRS128h(accBH, af, dwK); wgCommit(); }
    } else {
      chainRS128(accA, af, dwQ); wgCommit();
      if constexpr (RW == 2) {
        if constexpr (K136) { chainRS136(accB, ab, af, dwK); wgCommit(); }
        else                { chainRS128(accB, af, dwK); wgCommit(); }
      }
    }
#if !defined(AF3_GG_FAST) || AF3_GG_FAST
    if constexpr (!K136) {
      // Overlap bias shuffle + global scatter behind Q + K WGMMAs!
      float bA[4], bB[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&bA2[h]));
        const float2 fb2 = __half22float2(*reinterpret_cast<const __half2*>(&bB2[h]));
        float sA = fa2.x + fa2.y, sB = fb2.x + fb2.y;
        sA += __shfl_xor_sync(0xffffffffu, sA, 1); sA += __shfl_xor_sync(0xffffffffu, sA, 2);
        sB += __shfl_xor_sync(0xffffffffu, sB, 1); sB += __shfl_xor_sync(0xffffffffu, sB, 2);
        bA[h] = sA; bB[h] = sB;
      }
      const float myA = (q == 0) ? bA[0] : (q == 1) ? bA[1] : (q == 2) ? bA[2] : bA[3];
      const float myB = (q == 0) ? bB[0] : (q == 1) ? bB[1] : (q == 2) ? bB[2] : bB[3];
      const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
      const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
      const int bbB  = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myA);
        }
        if (bbB < p.n) {
          const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * myB);
        }
      }
    }
#endif

    auto epiStore = [&](auto blkTag, float (&acc)[64], bool needWait, bool startNextP) {
      constexpr int blk = decltype(blkTag)::value;
      fenceF(acc);
      uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sXY + 8192) : sXY;
      if (needWait) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + cw);
      }
      if (K8 && (blk == 1 || (Q8 && blk == 0))) {
        const float sc8 = blk ? 4.f : p.q8s;
        const uint32_t sw = (uint32_t)(rl & 7);
            const bool pkQ = blk == 0 && p.qPk;   // (fable #664b: [head][pos][32], 32-byte swizzle)
            const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
        const bool k8t = blk == 1 && cf_v8t && cf_k8tOn && !(EDGE && isEdge), skipOld = k8t && cf_v8only;
        if (!skipOld) {
#pragma unroll
        for (int nb = 0; nb < 16; ++nb) {
          const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
          const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb],     sc8 * acc[4 * nb + 1])),
                                e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
          *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = *reinterpret_cast<const uint16_t*>(&e0);
          *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = *reinterpret_cast<const uint16_t*>(&e1);
        }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer && !skipOld) {
          if constexpr (EDGE) {
            if (isEdge) {
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (ar + r < p.n)
                  tma3StoreHint(&p.mo8Edge, su(Ys) + (uint32_t)(r * 2048), 256 * blk, ar + r, b0, qkvPol);
              }
            } else {
              { if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol); }
            }
          } else {
            { if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol); }
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (DYN) {
            if (startNextP && tNxt < p.tiles) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issuePId(tNxt);
            }
          } else if (startNextP && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            issueP(k + 1);
          }
        }
        if (issuer && skipOld) asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (k8t) {   // (claude, K8T / ChatGPT #332: the e4m3 K tile once more as 4 heads x [64 keys][32 B], 2 KB row chunks
                     // ((rg * 4 + h) * T + t) * 4 + r after the V^T region - the PV8T flash loads a 4-row group's K in one 8 KB box)
          if (!skipOld) {
            barSync(1 + cw);
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + cw);
          }
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = ((uint32_t)(nb >> 2) * 2048u + ((uint32_t)(nb & 3) << 3) + 2u * q) ^ (((uint32_t)(rl >> 2) & 1u) << 4);   // (SW32)
            const __nv_fp8x2_e4m3 e0(make_float2(sc8 * acc[4 * nb], sc8 * acc[4 * nb + 1])), e1(make_float2(sc8 * acc[4 * nb + 2], sc8 * acc[4 * nb + 3]));
            *reinterpret_cast<uint16_t*>(Ys + rl * 32 + off) = *reinterpret_cast<const uint16_t*>(&e0);
            *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 32 + off) = *reinterpret_cast<const uint16_t*>(&e1);
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer) {
            if (cf_kv8p) {
              const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
              asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                           :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
            } else {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"   // (ChatGPT: one 4D box)
                           :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0), "r"(4 * ((b0) / 64) + ((ar) & 3)), "r"((ar) & ~3) : "memory");
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
          if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitK8(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
        }
        return;
      }
      const float vs = blk == 2 ? p.vs : 1.f;
      auto rndW = [](uint32_t w) -> uint32_t {
        if constexpr (KVRND && !K8 && blk == 1) return kvRndConst<7>(w);   // (#1162: Q8/K_RNE7/V8, compile-time zero-branch)
        else if constexpr (KVRND && !K8 && blk == 2) return kvRndConst<8>(w);
        else if constexpr (KVRND && !K8 && blk == 0) return kvRndConst<8>(w);
        else return w;
      };
      const bool qh = blk == 0 && p.qhs > 0.f;   // (QH: the queries rounded to f16, then times the attention's scale and rounded again - flash90's own arithmetic)
      auto qhw = [&](uint32_t w) -> uint32_t { if (qh) { const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w)); w = packH(f.x * p.qhs, f.y * p.qhs); } return w; };
      const bool b32k = !K8 && (blk == 1 || blk == 2) && cf_blk32kOn && !(EDGE && isEdge);
      const bool v8Direct = !EDGE && (blk == 2 && cf_v8t && cf_v8only);
      const bool skipOld16 = (b32k && cf_blk32kOnly) || v8Direct;
      if (!skipOld16) {
        if constexpr (QPK16 && !K8 && blk == 0 && !EDGE) {
          const uint32_t sw64 = (uint32_t)((rl >> 1) & 3);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = (uint32_t)(nb >> 2) * 4096u + (((uint32_t)(nb & 3) ^ sw64) << 4) + 4u * q;
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)rl * 64u)       = rndW(qhw(packH(vs * acc[4 * nb],     vs * acc[4 * nb + 1])));
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)(rl + 8) * 64u) = rndW(qhw(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3])));
          }
        } else {
          uint32_t e0[16], e1[16];
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            e0[nb] = rndW(qhw(packH(vs * acc[4 * nb],     vs * acc[4 * nb + 1])));
            e1[nb] = rndW(qhw(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3])));
          }
          stTile128(su(Ys), e0, e1, wiw, lane);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if constexpr (QPK16 && !K8 && blk == 0 && !EDGE) {
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mo), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0) : "memory");
          } else if constexpr (EDGE) {
            if (isEdge) {
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                if (ar + r < p.n) {
                  tma3StoreHint(&p.moEdge, su(Ys) + (uint32_t)(r * 2048),         blk * 128,      ar + r, b0, qkvPol);
                  tma3StoreHint(&p.moEdge, su(Ys) + 8192u + (uint32_t)(r * 2048), blk * 128 + 64, ar + r, b0, qkvPol);
                }
              }
            } else {
              if (!(blk == 2 && cf_v8only)) tma3StoreHint(&p.mo, su(Ys),         blk * 128,      cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              if (!(blk == 2 && cf_v8only)) tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
            }
          } else {
            if (!(blk == 2 && cf_v8only)) tma3StoreHint(&p.mo, su(Ys),         blk * 128,      cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
            if (!(blk == 2 && cf_v8only)) tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          if constexpr (DYN) {
            if (startNextP && tNxt < p.tiles) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issuePId(tNxt);
            }
          } else if (startNextP && k + 1 < nIter) {
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
            issueP(k + 1);
          }
        }
      }
      if (b32k) {
        if (!skipOld16) {
          barSync(1 + cw);
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + cw);
        }
        const int tkSlot = (TK && p.tkTileSlot) ? p.tkTileSlot[b0 / 64] : -1000000;
        if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            float a0 = vs * acc[4 * nb],     a1 = vs * acc[4 * nb + 1];
            float b0v = vs * acc[4 * nb + 2], b1v = vs * acc[4 * nb + 3];
            a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
            a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
            b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8); b0v += __shfl_xor_sync(~0u, b0v, 16);
            b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8); b1v += __shfl_xor_sync(~0u, b1v, 16);
            if ((lane & 28) == 0) {
              const uint32_t hBase = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 4) + 4u * q;
              *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)wiw * 64u)       = rndW(packH(a0 * 0.125f, a1 * 0.125f));
              *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)(4 + wiw) * 64u) = rndW(packH(b0v * 0.125f, b1v * 0.125f));
            }
          }
          barSync(1 + cw);
          {
            const int tw = tid & 127, hh = tw >> 5, sub = tw & 31, kk = sub >> 2, q4 = sub & 3;
            const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
            const int kDst = ((tkSlot >> 1) & 3) * 16 + (kk < 4 ? (4 * (tkSlot & 1) + kk) : (8 + 4 * (tkSlot & 1) + (kk - 4)));
            const size_t rgh = (size_t)((ar & ~3) + hh), tDst = (size_t)(tkSlot >> 3);
            const size_t sub8 = 8u * tDst + 2u * (size_t)(ar & 3) + (size_t)(blk == 2 ? 1 : 0);
            const size_t dstOff = (rgh * (size_t)p.tkTilesM * 8u + sub8) * 4096u + (size_t)kDst * 64u + (size_t)q4 * 16u;
            *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
          }
          barSync(1 + cw);
        } else if (tkSlot >= 0) {
          const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
          const uint32_t swLo = ((uint32_t)kLo >> 1) & 3u, swHi = ((uint32_t)kHi >> 1) & 3u;
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            float a0 = vs * acc[4 * nb],     a1 = vs * acc[4 * nb + 1];
            float b0v = vs * acc[4 * nb + 2], b1v = vs * acc[4 * nb + 3];
            a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
            a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
            b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8);
            b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8);
            if ((lane & 12) == 0) {
              const uint32_t hBase = (uint32_t)(nb >> 2) * 1024u + 4u * q;
              *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swLo) << 4) + (uint32_t)kLo * 64u) = rndW(packH(a0 * 0.25f, a1 * 0.25f));
              *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swHi) << 4) + (uint32_t)kHi * 64u) = rndW(packH(b0v * 0.25f, b1v * 0.25f));
            }
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer) {
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mtkK), "r"(su(Ys)), "r"(0), "r"((tkSlot & 3) * 16),
                            "r"(8 * (tkSlot >> 2) + 2 * ((ar) & 3) + (blk == 2 ? 1 : 0)), "r"((ar) & ~3) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        } else {
          const uint32_t sw64 = (uint32_t)((rl >> 1) & 3);
#pragma unroll
          for (int nb = 0; nb < 16; ++nb) {
            const uint32_t off = (uint32_t)(nb >> 2) * 4096u + (((uint32_t)(nb & 3) ^ sw64) << 4) + 4u * q;
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)rl * 64u) = rndW(packH(vs * acc[4 * nb], vs * acc[4 * nb + 1]));
            *reinterpret_cast<uint32_t*>(Ys + off + (uint32_t)(rl + 8) * 64u) = rndW(packH(vs * acc[4 * nb + 2], vs * acc[4 * nb + 3]));
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer) {
            const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : ((b0) / 64);
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                         :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0),
                            "r"(8 * tOut + 2 * ((ar) & 3) + (blk == 2 ? 1 : 0)), "r"((ar) & ~3) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
          if (p.lmKvDst) { fl90::lm64EmitBlk32K(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, blk == 2 ? 1 : 0, tid & 127); barSync(1 + cw); }
        }
      }
      // (claude / ChatGPT / gemini #411: PV8T column, keys in 0 8 1 9 2 10 .. order matching flash prmt 0x6240.
      //  V8ONLY: packed straight from accumulators via 4 STSM.x4.trans per warp — no Ys f16 fill, no ldmatrix, no second read wait.)
      if (v8Direct) {
        const uint32_t ysA = su(Ys);
#pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
          uint32_t rg[4];
#pragma unroll
          for (int ii = 0; ii < 4; ++ii) {
            const int nb = 4 * grp + ii;
            uint32_t h0 = packH(vs * acc[4 * nb], vs * acc[4 * nb + 2]), h1 = packH(vs * acc[4 * nb + 1], vs * acc[4 * nb + 3]);
            uint16_t e0, e1;
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h0) : "r"(h0), "r"(p.v8sc));
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h1) : "r"(h1), "r"(p.v8sc));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e0) : "r"(h0));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e1) : "r"(h1));
            rg[ii] = (uint32_t)e0 | ((uint32_t)e1 << 16);
          }
          const uint32_t c = (uint32_t)(32 * grp + lane);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                       :: "r"(ysA + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if (cf_kv8p) {
            const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitV8T(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
      } else if (!EDGE && blk == 2 && cf_v8t) {
        uint32_t vr[32];
        const uint32_t ysA = su(Ys);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int pos = 8 * (4 * j + (lane >> 3)) + (lane & 7);
            const uint32_t cc = (uint32_t)((wiw & 1) * 4 + dg);
            const uint32_t a = ysA + (uint32_t)(wiw >> 1) * 8192u + (uint32_t)pos * 128u + ((cc ^ (uint32_t)(pos & 7)) << 4);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(vr[8 * dg + 4 * j]), "=r"(vr[8 * dg + 4 * j + 1]), "=r"(vr[8 * dg + 4 * j + 2]), "=r"(vr[8 * dg + 4 * j + 3])
                         : "r"(a) : "memory");
          }
        }
        barSync(1 + cw);
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        barSync(1 + cw);
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) {
          uint32_t e[8];
#pragma unroll
          for (int kb = 0; kb < 8; ++kb) {
            uint32_t h; uint16_t e16;
            asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(h) : "r"(vr[8 * dg + kb]), "r"(p.v8sc));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e16) : "r"(h));
            e[kb] = e16;
          }
          const int c = 32 * wiw + 8 * dg + g;
          const uint32_t swz = (uint32_t)((c >> 1) & 3) << 4;
#pragma unroll
          for (int qq = 0; qq < 4; ++qq)
            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(ysA + (uint32_t)c * 64u + ((uint32_t)(16 * qq + 4 * q) ^ swz)), "r"(__byte_perm(e[2 * qq] | (e[2 * qq + 1] << 16), 0u, 0x3120)) : "memory");   // (#411 key order 0 8 1 9 ..: the flash P uses prmt 0x6240; ChatGPT 0x3120 one-input form)
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        barSync(1 + cw);
        if (issuer) {
          if (cf_kv8p) {
            const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
          } else {
            asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                         :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
          }
          asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitV8T(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
      }
    };

    if constexpr (HACC_QKV) {
      auto epiStoreH = [&](auto blkTag, uint32_t (&accH)[32], bool needWait, bool startNextP) {
        constexpr int blk = decltype(blkTag)::value;
        ggFenceR32(accH);
        uint8_t* Ys = (K8 && Q8 && blk == 1) ? (sXY + 8192) : sXY;
        if (needWait) {
          if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
          barSync(1 + cw);
        }
        if constexpr (K8) {
          if (blk == 1 || (Q8 && blk == 0)) {
            const float sc8 = blk ? 4.f : p.q8s;
            const uint32_t scH = packH(sc8, sc8);
            const uint32_t sw = (uint32_t)(rl & 7);
            const bool pkQ = blk == 0 && p.qPk;   // (fable #664b: [head][pos][32], 32-byte swizzle)
            const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
            const bool k8t = blk == 1 && cf_v8t && cf_k8tOn && !(EDGE && isEdge), skipOld = k8t && cf_v8only;
            if (!skipOld) {
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                     : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
                uint32_t h0, h1; uint16_t e0, e1;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
                *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
              }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer && !skipOld) {
              if constexpr (EDGE) {
                if (isEdge) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) {
                    if (ar + r < p.n)
                      tma3StoreHint(&p.mo8Edge, su(Ys) + (uint32_t)(r * 2048), 256 * blk, ar + r, b0, qkvPol);
                  }
                } else {
                  { if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol); }
                }
              } else {
                { if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                         :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
              else tma3StoreHint(&p.mo8, su(Ys), 256 * blk, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol); }
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              if constexpr (DYN) {
                if (startNextP && tNxt < p.tiles) {
                  asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                  issuePId(tNxt);
                }
              } else if (startNextP && k + 1 < nIter) {
                asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                issueP(k + 1);
              }
            }
            if (issuer && skipOld) asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            if (k8t) {
              if (!skipOld) {
                barSync(1 + cw);
                if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
                barSync(1 + cw);
              }
#pragma unroll
              for (int nb = 0; nb < 16; ++nb) {
                const uint32_t off = ((uint32_t)(nb >> 2) * 2048u + ((uint32_t)(nb & 3) << 3) + 2u * q) ^ (((uint32_t)(rl >> 2) & 1u) << 4);
                uint32_t h0, h1; uint16_t e0, e1;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
                *reinterpret_cast<uint16_t*>(Ys + rl * 32 + off)       = e0;
                *reinterpret_cast<uint16_t*>(Ys + (rl + 8) * 32 + off) = e1;
              }
              asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
              barSync(1 + cw);
              if (issuer) {
                if (cf_kv8p) {
                  const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
                  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(32 * z + 4 * r), "r"(0) : "memory");
                } else {
                  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                               :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0), "r"(4 * ((b0) / 64) + ((ar) & 3)), "r"((ar) & ~3) : "memory");
                }
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              }
              if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitK8(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
            }
            return;
          }
          // blk == 2 (V in 8a2): v8Direct uses ChatGPT's 1-PRMT 0x5140 shortcut with exact 1/16 scale (0x2c002c00u under v8onlySafe)
          const bool v8Direct = !EDGE && (blk == 2 && cf_v8t && cf_v8only);
          if (v8Direct) {
            const uint32_t ysA = su(Ys);
            constexpr uint32_t vsc = 0x2c002c00u;
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
              uint32_t rg[4];
#pragma unroll
              for (int ii = 0; ii < 4; ++ii) {
                const int nb = 4 * grp + ii;
                uint32_t hA, hB; uint16_t eA, eB;
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hA) : "r"(accH[2 * nb]),     "r"(vsc));
                asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hB) : "r"(accH[2 * nb + 1]), "r"(vsc));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eA) : "r"(hA));
                asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(eB) : "r"(hB));
                rg[ii] = __byte_perm((uint32_t)eA, (uint32_t)eB, 0x5140u);
              }
              const uint32_t c = (uint32_t)(32 * grp + lane);
              asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
                           :: "r"(ysA + c * 64u + ((uint32_t)(16 * wiw) ^ (((c >> 1) & 3u) << 4))), "r"(rg[0]), "r"(rg[1]), "r"(rg[2]), "r"(rg[3]) : "memory");
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              if (cf_kv8p) {
                const int z = (ar >> 2) * p.k8tT + (b0 / 64), r = ar & 3;
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mv8t), "r"(ysA), "r"(128 * r), "r"(8 * z + 4), "r"(0) : "memory");
              } else {
                asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                             :: "l"(&p.mv8t), "r"(ysA), "r"(0), "r"(2 * b0), "r"(ar) : "memory");
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            if (p.lmKvDst && cf_kv8p) { fl90::lm64EmitV8T(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, p.k8tT, tid & 127); barSync(1 + cw); }
            return;
          }
          // Non-v8Direct in 8a2 (EDGE or !cf_v8t): fall through to half2 stTile128 store (untrimmed)
        }
        if constexpr (!K8 && blk == 0) {
          if (p.q8_16) {
            const float q8s16 = (KVRND ? (p.qhs * 1.1377f) : p.qhs);
            const uint32_t scH = packH(q8s16, q8s16);
            const uint32_t sw = (uint32_t)(rl & 7);
            const bool pkQ = p.qPk && !(EDGE && isEdge);
            const uint32_t rowB = pkQ ? 32u : 128u, swP = ((uint32_t)rl >> 2) & 1u;
            uint32_t ov0 = 0u, ov1 = 0u;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const uint32_t off = pkQ ? ((uint32_t)(nb >> 2) * 2048u + ((((uint32_t)(nb >> 1) & 1u) ^ swP) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q)
                                       : ((((uint32_t)(nb >> 1) ^ sw) << 4) + ((uint32_t)(nb & 1) << 3) + 2u * q);
              uint32_t h0, h1; uint16_t e0, e1;
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h0) : "r"(accH[2 * nb]),     "r"(scH));
              asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h1) : "r"(accH[2 * nb + 1]), "r"(scH));
              ov0 |= (h0 & 0x7c007c00u) + 0x04000400u;
              ov1 |= (h1 & 0x7c007c00u) + 0x04000400u;
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e0) : "r"(h0));
              asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e1) : "r"(h1));
              if constexpr (KVRND) { e0 &= (uint16_t)0xfcfcu; e1 &= (uint16_t)0xfcfcu; }
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)rl * rowB + off)       = e0;
              *reinterpret_cast<uint16_t*>(Ys + (uint32_t)(rl + 8) * rowB + off) = e1;
            }
            const bool live0 = (EDGE && isEdge) ? (ar + (rl >> 4) < p.n && b0 + (rl & 15) < p.n) : (b0 + rl < p.n);
            const bool live1 = (EDGE && isEdge) ? (ar + ((rl + 8) >> 4) < p.n && b0 + ((rl + 8) & 15) < p.n) : (b0 + rl + 8 < p.n);
            if ((((live0 ? ov0 : 0u) | (live1 ? ov1 : 0u)) & 0x80008000u) && p.pvOvf)
              atomicExch(p.pvOvf, 1u);
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              if constexpr (EDGE) {
                if (isEdge) {
#pragma unroll
                  for (int r = 0; r < 4; ++r) {
                    if (ar + r < p.n)
                      tma3StoreHint(&p.mo8Edge, su(Ys) + (uint32_t)(r * 2048), 0, ar + r, b0, qkvPol);
                  }
                } else if (pkQ) {
                  asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                               :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
                } else {
                  tma3StoreHint(&p.mo8, su(Ys), 0, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                }
              } else {
                if (pkQ) asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;\n"
                                      :: "l"(&p.mo8), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0), "l"(qkvPol) : "memory");
                else tma3StoreHint(&p.mo8, su(Ys), 0, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              }
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
              if constexpr (DYN) {
                if (startNextP && tNxt < p.tiles) {
                  asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                  issuePId(tNxt);
                }
              } else if (startNextP && k + 1 < nIter) {
                asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                issueP(k + 1);
              }
            }
            return;
          }
        }
        // !K8 (16a2 HACC16) or K8 EDGE/!v8t fallback for blk == 2
        // (#1170: 1-op scaled truncation for KVRND16: K6 & 0xffc0ffc0 with KSHIFT=21.5 (step 1, a cell centred on K = 0; 7 bits at 21 lost .0025 lDDT at natural 1,400), V8/Q8 & 0xff00ff00 with 1.09039x)
        const bool qh = !K8 && blk == 0 && p.qhs > 0.f;
        const float qhsEff = (!K8 && KVRND) ? (p.qhs * 1.09039f) : p.qhs;
        const uint32_t qhsH = qh ? packH(qhsEff, qhsEff) : 0x3c003c00u;
        const float vsEff = (blk == 2) ? (p.vs * ((!K8 && KVRND) ? 1.09039f : 1.f)) : 1.f;
        const bool vsOn = blk == 2 && vsEff != 1.f;
        const uint32_t vsH = vsOn ? packH(vsEff, vsEff) : 0x3c003c00u;
        auto xformH = [&](uint32_t w) -> uint32_t {
          if constexpr (blk == 0) {
            if (qh) asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(w) : "r"(w), "r"(qhsH));
            if constexpr (!K8 && KVRND) return w & 0xff00ff00u;
            return w;
          } else if constexpr (blk == 1) {
            if constexpr (!K8 && KVRND) return w & 0xffc0ffc0u;
            else return w;
          } else {
            if (vsOn) asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(w) : "r"(w), "r"(vsH));
            if constexpr (!K8 && KVRND) return w & 0xff00ff00u;
            else return w;
          }
        };
        const bool b32k = !K8 && (blk == 1 || blk == 2) && cf_blk32kOn && !(EDGE && isEdge);
        const bool skipOld16 = (b32k && cf_blk32kOnly);
        if (!skipOld16) {
          if constexpr (QPK16 && !K8 && blk == 0 && !EDGE) {
            const uint32_t sRow = (uint32_t)(16 * wiw + (lane & 15));
            const uint32_t sSw = (sRow >> 1) & 3u, sHi = (uint32_t)(lane >> 4), sRb = su(Ys) + sRow * 64u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const uint32_t ch = (uint32_t)(2 * (k & 1)) + sHi;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                           :: "r"(sRb + (uint32_t)(k >> 1) * 4096u + ((ch ^ sSw) << 4)),
                              "r"(xformH(accH[4 * k + 0])), "r"(xformH(accH[4 * k + 1])),
                              "r"(xformH(accH[4 * k + 2])), "r"(xformH(accH[4 * k + 3])) : "memory");
            }
          } else {
            uint32_t e0[16], e1[16];
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              e0[nb] = xformH(accH[2 * nb]);
              e1[nb] = xformH(accH[2 * nb + 1]);
            }
            stTile128(su(Ys), e0, e1, wiw, lane);
          }
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          barSync(1 + cw);
          if (issuer) {
            if constexpr (QPK16 && !K8 && blk == 0 && !EDGE) {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                           :: "l"(&p.mo), "r"(su(Ys)), "r"(0), "r"(cf_tt ? b0 : ar), "r"(cf_tt ? ar : b0), "r"(0) : "memory");
            } else if constexpr (EDGE) {
              if (isEdge) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                  if (ar + r < p.n) {
                    tma3StoreHint(&p.moEdge, su(Ys) + (uint32_t)(r * 2048),         blk * 128,      ar + r, b0, qkvPol);
                    tma3StoreHint(&p.moEdge, su(Ys) + 8192u + (uint32_t)(r * 2048), blk * 128 + 64, ar + r, b0, qkvPol);
                  }
                }
              } else {
                tma3StoreHint(&p.mo, su(Ys),         blk * 128,      cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
                tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              }
            } else {
              tma3StoreHint(&p.mo, su(Ys),         blk * 128,      cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
              tma3StoreHint(&p.mo, su(Ys) + 8192u, blk * 128 + 64, cf_tt ? b0 : ar, cf_tt ? ar : b0, qkvPol);
            }
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            if constexpr (DYN) {
              if (startNextP && tNxt < p.tiles) {
                asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
                issuePId(tNxt);
              }
            } else if (startNextP && k + 1 < nIter) {
              asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
              issueP(k + 1);
            }
          }
        }
        if (b32k) {
          if (!skipOld16) {
            barSync(1 + cw);
            if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
            barSync(1 + cw);
          }
          const int tkSlot = (TK && p.tkTileSlot) ? p.tkTileSlot[b0 / 64] : -1000000;
          if (tkSlot >= 0 && p.tkG == 8) {
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
              const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
              float a0 = vsEff * fa.x, a1 = vsEff * fa.y, b0v = vsEff * fb.x, b1v = vsEff * fb.y;
              a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8); a0 += __shfl_xor_sync(~0u, a0, 16);
              a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8); a1 += __shfl_xor_sync(~0u, a1, 16);
              b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8); b0v += __shfl_xor_sync(~0u, b0v, 16);
              b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8); b1v += __shfl_xor_sync(~0u, b1v, 16);
              if ((lane & 28) == 0) {
                const uint32_t hBase = (uint32_t)(nb >> 2) * 512u + ((uint32_t)(nb & 3) << 4) + 4u * q;
                uint32_t wLo = packH(a0 * 0.125f, a1 * 0.125f);
                uint32_t wHi = packH(b0v * 0.125f, b1v * 0.125f);
                if constexpr (!K8 && KVRND) {
                  const uint32_t m = (blk == 1) ? 0xffc0ffc0u : 0xff00ff00u;
                  wLo &= m; wHi &= m;
                }
                *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)wiw * 64u)       = wLo;
                *reinterpret_cast<uint32_t*>(Ys + hBase + (uint32_t)(4 + wiw) * 64u) = wHi;
              }
            }
            barSync(1 + cw);
            {
              const int tw = tid & 127, hh = tw >> 5, sub = tw & 31, kk = sub >> 2, q4 = sub & 3;
              const uint4 v16 = reinterpret_cast<const uint4*>(Ys)[tw];
              const int kDst = ((tkSlot >> 1) & 3) * 16 + (kk < 4 ? (4 * (tkSlot & 1) + kk) : (8 + 4 * (tkSlot & 1) + (kk - 4)));
              const size_t rgh = (size_t)((ar & ~3) + hh), tDst = (size_t)(tkSlot >> 3);
              const size_t sub8 = 8u * tDst + 2u * (size_t)(ar & 3) + (size_t)(blk == 2 ? 1 : 0);
              const size_t dstOff = (rgh * (size_t)p.tkTilesM * 8u + sub8) * 4096u + (size_t)kDst * 64u + (size_t)q4 * 16u;
              *reinterpret_cast<uint4*>(p.tkKvDst + dstOff) = v16;
            }
            barSync(1 + cw);
          } else if (tkSlot >= 0) {
            const int kLo = 2 * wiw + (lane >> 4), kHi = kLo + 8;
            const uint32_t swLo = ((uint32_t)kLo >> 1) & 3u, swHi = ((uint32_t)kHi >> 1) & 3u;
#pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
              const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb]));
              const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&accH[2 * nb + 1]));
              float a0 = vsEff * fa.x, a1 = vsEff * fa.y, b0v = vsEff * fb.x, b1v = vsEff * fb.y;
              a0 += __shfl_xor_sync(~0u, a0, 4); a0 += __shfl_xor_sync(~0u, a0, 8);
              a1 += __shfl_xor_sync(~0u, a1, 4); a1 += __shfl_xor_sync(~0u, a1, 8);
              b0v += __shfl_xor_sync(~0u, b0v, 4); b0v += __shfl_xor_sync(~0u, b0v, 8);
              b1v += __shfl_xor_sync(~0u, b1v, 4); b1v += __shfl_xor_sync(~0u, b1v, 8);
              if ((lane & 12) == 0) {
                const uint32_t hBase = (uint32_t)(nb >> 2) * 1024u + 4u * q;
                uint32_t wLo = packH(a0 * 0.25f, a1 * 0.25f);
                uint32_t wHi = packH(b0v * 0.25f, b1v * 0.25f);
                if constexpr (!K8 && KVRND) {
                  const uint32_t m = (blk == 1) ? 0xffc0ffc0u : 0xff00ff00u;
                  wLo &= m; wHi &= m;
                }
                *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swLo) << 4) + (uint32_t)kLo * 64u) = wLo;
                *reinterpret_cast<uint32_t*>(Ys + hBase + (((uint32_t)(nb & 3) ^ swHi) << 4) + (uint32_t)kHi * 64u) = wHi;
              }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                           :: "l"(&p.mtkK), "r"(su(Ys)), "r"(0), "r"((tkSlot & 3) * 16),
                              "r"(8 * (tkSlot >> 2) + 2 * ((ar) & 3) + (blk == 2 ? 1 : 0)), "r"((ar) & ~3) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
          } else {
            const uint32_t sRow = (uint32_t)(16 * wiw + (lane & 15));
            const uint32_t sSw = (sRow >> 1) & 3u, sHi = (uint32_t)(lane >> 4), sRb = su(Ys) + sRow * 64u;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const uint32_t ch = (uint32_t)(2 * (k & 1)) + sHi;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1,%2,%3,%4};\n"
                           :: "r"(sRb + (uint32_t)(k >> 1) * 4096u + ((ch ^ sSw) << 4)),
                              "r"(xformH(accH[4 * k + 0])), "r"(xformH(accH[4 * k + 1])),
                              "r"(xformH(accH[4 * k + 2])), "r"(xformH(accH[4 * k + 3])) : "memory");
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            barSync(1 + cw);
            if (issuer) {
              const int tOut = (tkSlot != -1000000) ? (-1 - tkSlot) : ((b0) / 64);
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group [%0, {%2, %3, %4, %5}], [%1];\n"
                           :: "l"(&p.mk8t), "r"(su(Ys)), "r"(0), "r"(0),
                              "r"(8 * tOut + 2 * ((ar) & 3) + (blk == 2 ? 1 : 0)), "r"((ar) & ~3) : "memory");
              asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            }
            if (p.lmKvDst) { fl90::lm64EmitBlk32K(Ys, p.lmKvDst, ar, b0 / 64, p.n, p.lmRg4, blk == 2 ? 1 : 0, tid & 127); barSync(1 + cw); }
          }
        }
      };

      if (pf && (DYN ? (tNxt < p.tiles) : (k + 1 < nIter))) {
        barWait(xFull + cw, (k + 1) & 1);
        loadX();
        barSync(1 + cw);
      }
      wgWait1();
      epiStoreH(std::integral_constant<int, 0>{}, accAH, SHARED_P, !SHARED_P);

      wgFence();
      ggChainRS128h(accAH, af, dwV); wgCommit();

      wgWait1();
      if constexpr (K136) {
        asm volatile("" : "+r"(abH[0]), "+r"(abH[1]) :: "memory");
        const float ab0 = __half2float(__low2half(*reinterpret_cast<const __half2*>(&abH[0])));
        const float ab2 = __half2float(__low2half(*reinterpret_cast<const __half2*>(&abH[1])));
        const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
        const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
        const int bbB  = bbA + 8;
        if (rowA < p.n) {
          if (bbA < p.n) {
            const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
            p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab0);
          }
          if (bbB < p.n) {
            const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
            p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab2);
          }
        }
      }
      epiStoreH(std::integral_constant<int, 1>{}, accBH, !(K8 && Q8), false);

      wgWait0();
      epiStoreH(std::integral_constant<int, 2>{}, accAH, true, false);
    } else if constexpr (RW == 3) {
      wgWait0();
      epiStore(std::integral_constant<int, 0>{}, accA, false, true);

      wgFence();
      chainRS136(accA, ab, af, dwK); wgCommit();
      wgWait0();
      asm volatile("" : "+f"(ab[0]), "+f"(ab[1]), "+f"(ab[2]), "+f"(ab[3]) :: "memory");
      const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
      const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
      const int bbB  = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab[0]);
        }
        if (bbB < p.n) {
          const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab[2]);
        }
      }
      epiStore(std::integral_constant<int, 1>{}, accA, !(K8 && Q8), false);

      wgFence();
      chainRS128(accA, af, dwV); wgCommit();
      wgWait0();
      epiStore(std::integral_constant<int, 2>{}, accA, true, false);
    } else {
    if (pf && (DYN ? (tNxt < p.tiles) : (k + 1 < nIter))) {                   // (the next tile's x into registers, its buffer then the epilogues')
      barWait(xFull + cw, (k + 1) & 1);
      loadX();
      barSync(1 + cw);
    }
    wgWait1();
    epiStore(std::integral_constant<int, 0>{}, accA, false, true);

    wgFence();
    chainRS128(accA, af, dwV); wgCommit();

    wgWait1();
    if constexpr (K136) {
      asm volatile("" : "+f"(ab[0]), "+f"(ab[1]), "+f"(ab[2]), "+f"(ab[3]) :: "memory");
      const int rowA = (EDGE && isEdge) ? (ar + wiw) : ar;
      const int bbA  = b0 + ((EDGE && isEdge) ? g : (int)rl);
      const int bbB  = bbA + 8;
      if (rowA < p.n) {
        if (bbA < p.n) {
          const size_t ii = cf_swap ? (size_t)bbA : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbA;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab[0]);
        }
        if (bbB < p.n) {
          const size_t ii = cf_swap ? (size_t)bbB : (size_t)rowA, jj = cf_swap ? (size_t)rowA : (size_t)bbB;
          p.bias[((size_t)q * p.n + ii) * p.stride + jj] = __float2half(LOG2E * ab[2]);
        }
      }
    }
    epiStore(std::integral_constant<int, 1>{}, accB, !(K8 && Q8), false);

    wgWait0();
    epiStore(std::integral_constant<int, 2>{}, accA, true, false);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) fenceR4(af[e]);
    }

    if (!pf && !SEP_X && issuer && (DYN ? (tNxt < p.tiles) : (k + 1 < nIter))) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if constexpr (SHARED_P) {
        if constexpr (DYN) issuePId(tNxt); else issueP(k + 1);
      } else {
        if constexpr (DYN) issueXId(tNxt); else issueX(k + 1);
      }
    }
    if constexpr (DYN) tCur = tNxt;
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

// Zero-sum LayerNorm fold (c = 0.25): folds gamma and beta into K-major [N][C] half weight rows n0..n0+N-1.
__global__ void foldZeroSumRowsK(const half* __restrict__ src, int ldN, int n0,
                                 const float* __restrict__ g, const float* __restrict__ b, half* __restrict__ dst, float kshift, float vshift, int rnd) {
  const int n = (int)blockIdx.x, k = (int)threadIdx.x;
  const float w = __half2float(src[(size_t)k * ldN + (size_t)(n0 + n)]);
  const float a = g[k] * w;
  float sA = a, sB = b[k] * w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { sA += __shfl_xor_sync(~0u, sA, o); sB += __shfl_xor_sync(~0u, sB, o); }
  __shared__ float pA[4], pB[4];
  if ((k & 31) == 0) { pA[k >> 5] = sA; pB[k >> 5] = sB; }
  __syncthreads();
  const float delta = (4.f * (pB[0] + pB[1] + pB[2] + pB[3]) - (pA[0] + pA[1] + pA[2] + pA[3])) * (1.f / C);
  const float sh = n0 + n >= 128 && n0 + n < 256 ? kshift : n0 + n >= 256 && n0 + n < 384 ? vshift : 0.f;
  dst[(size_t)n * C + k] = wRoundH(__float2half_rn(a + delta + sh), sh != 0.f ? min(rnd & 15, 5) : rnd);   // (#1192: a shifted row's step is the shift's: at most t = 5, amax = 0 there)
}
