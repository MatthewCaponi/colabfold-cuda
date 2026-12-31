#pragma once
// Host-only setup for the dense 8af2e7368 producer comparison. The caller
// includes the stock headers with AF3_Z_F16=1 and provides CK.
template<int D>
CUtensorMap map(CUtensorMapDataType type, void *base,
                std::array<cuuint64_t,D> dims, std::array<cuuint64_t,D-1> strides,
                std::array<cuuint32_t,D> box, CUtensorMapSwizzle swizzle) {
    CUtensorMap tensor{};
    std::array<cuuint32_t,D> step;
    step.fill(1);
    auto status = cuTensorMapEncodeTiled(&tensor, type, D, base, dims.data(),
        strides.data(), box.data(), step.data(), CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle, D == 3 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        std::fprintf(stderr, "producer %dD TMA encoding error %d\n", D, int(status));
        std::abort();
    }
    return tensor;
}

struct Buff {
    tout90::ParamsTG r{};
    rowcol8_90::ParamsGC8 c{};
    uint8_t *pair{}, *initPair{}, *prod{}, *ro{}, *co{};
    unsigned *ovf{};
    size_t qbytes{}, kvbytes{}, bytes{}, pairbytes{};
    uint8_t *weights{};
    int8_t *rowWb{};
    float *coeff{};
};

inline void setup(Buff &b, int n, int seed, int pm) {
    static_assert(AF3_Z_F16 == 1, "stock dense pair stream requires FP16");
    if (b.pair || (n != 800 && n != 1000 && n != 1200) || (pm != 2 && pm != 3)) {
        std::fprintf(stderr, "invalid producer setup: n=%d pm=%d\n", n, pm);
        std::abort();
    }
    using U = cuuint64_t;
    // trianglePlaneSize(n,128), gridBiasStride(n), qPackedOn(n).
    const U N = n, Lp = n == 800 ? 896 : n == 1000 ? 1024 : 1216;
    const U T = (N + 63) / 64, RT = ((N + 3) / 4) * T, plane = Lp * Lp;
    const int stride = int(64 * T);
    const bool qPk = n != 800;
    const float q8s = 0.25f * (1.f / sqrtf(32.f)) * 1.4426950408889634f;
    b.qbytes = 128 * N * N;
    b.kvbytes = 65536 * RT;
    b.bytes = b.qbytes + b.kvbytes + 8 * N * stride;
    b.pairbytes = 256 * N * N;
    auto guarded = [](uint8_t *&dst, size_t bytes) {
        uint8_t *raw{};
        CK(cudaMalloc(&raw, bytes + 512));
        CK(cudaMemset(raw, 0xcd, bytes + 512));
        dst = raw + 256;
    };
    guarded(b.pair, b.pairbytes);
    guarded(b.ro, b.bytes);
    guarded(b.co, b.bytes);
    CK(cudaMalloc(&b.initPair, b.pairbytes));
    // PM2/3 use the first byte plane per channel. Reserve the full stock
    // scratch extent for the prefetched but inactive BF16 edge descriptor.
    CK(cudaMalloc(&b.prod, 256 * plane));
    CK(cudaMalloc(&b.ovf, sizeof(unsigned)));
    CK(cudaMemset(b.ovf, 0, sizeof(unsigned)));

    // Counter-based host fill. Use the same pair and weights in PM2/PM3.
    auto hash = [seed](uint32_t i) {
        uint32_t x = i ^ uint32_t(seed);
        x ^= x >> 16; x *= 0x7feb352du;
        x ^= x >> 15; x *= 0x846ca68bu;
        return x ^ (x >> 16);
    };
    {
        std::vector<uint16_t> tmp(1u << 21);
        for (size_t off = 0; off < b.pairbytes / 2; off += tmp.size()) {
            size_t count = std::min(tmp.size(), b.pairbytes / 2 - off);
            for (size_t j = 0; j < count; ++j) {
                // Finite signed FP16 in [0.125,2) by magnitude.
                tmp[j] = uint16_t(0x3000u | (hash(uint32_t(off + j)) & 0x8fffu));
            }
            CK(cudaMemcpy(b.initPair + off * 2, tmp.data(), count * 2, cudaMemcpyHostToDevice));
        }
    }
    CK(cudaMemcpy(b.pair, b.initPair, b.pairbytes, cudaMemcpyDeviceToDevice));
    {
        std::vector<uint8_t> tmp(1u << 22);
        const size_t countBytes = 128 * plane;
        for (size_t off = 0; off < countBytes; off += tmp.size()) {
            size_t count = std::min(tmp.size(), countBytes - off);
            for (size_t j = 0; j < count; ++j) {
                uint32_t x = hash(uint32_t(off + j) ^ 0xa82719b3u);
                int mag = 1 + int(x % 63);
                tmp[j] = pm == 3 ? uint8_t((x & 0x80u) ? -mag : mag)
                                 : uint8_t((x & 0x80u) | (0x28u + x % 24));
            }
            CK(cudaMemcpy(b.prod + off, tmp.data(), count, cudaMemcpyHostToDevice));
        }
    }
    // Two independent packed S8 projections and bias weights. Row TMA
    // reads 8 bias rows (the last 4 zero), column loads only 4 bias rows.
    constexpr size_t W = 392 * 128, E = 128 * 128;
    std::vector<uint8_t> w(2 * W + 2 * E, 0);
    for (size_t i = 0; i < w.size(); ++i) {
        uint32_t x = hash(uint32_t(i) ^ 0x3b721adcu);
        if (i >= 2 * W) w[i] = uint8_t((x & 0x80u) | (0x20u + x % 24)); // E4M3
        else if (i % W < 388 * 128) w[i] = uint8_t(int(x % 127) - 63);
    }
    CK(cudaMalloc(&b.weights, w.size()));
    CK(cudaMemcpy(b.weights, w.data(), w.size(), cudaMemcpyHostToDevice));
    // Scales in physical projection order, two 128-element offsets, then
    // one product scale per channel for PM3 and a unit-scale epsilon.
    std::array<float, 32 + 3 * 128 + 1> coeff{};
    for (int i = 0; i < 32; ++i) coeff[i] = 0.002f + 0.00005f * (i % 16);
    for (int i = 0; i < 256; ++i)
        coeff[32 + i] = (int(hash(i ^ 0x53ed62a1u) & 255u) - 128) / 4096.f;
    for (int i = 0; i < 128; ++i) coeff[288 + i] = (32 + (i % 8)) / 1024.f;
    coeff.back() = 1e-5f;
    CK(cudaMalloc(&b.coeff, sizeof(coeff)));
    CK(cudaMemcpy(b.coeff, coeff.data(), sizeof(coeff), cudaMemcpyHostToDevice));

    // Shared Q/K/V output geometry from tout90.cuh and goutggin90.cuh.
    auto projection = [&](auto &p, uint8_t *out, uint8_t *weights) {
        uint8_t *kv = out + b.qbytes;
        p.bias = reinterpret_cast<half *>(kv + b.kvbytes);
        p.stride = stride;
        p.qPk = qPk;
        p.q8s = q8s;
        p.kvrnd8 = 3;
        p.pvOvf = b.ovf;
        p.mwqkv = map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT8, weights,
            {128,384,1}, {128,49152}, {128,128,1}, CU_TENSOR_MAP_SWIZZLE_128B);
        p.mk8t = map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT32, kv,
            {128,32*RT,4}, {512,16384*RT}, {128,4,4}, CU_TENSOR_MAP_SWIZZLE_NONE);
        p.mv8t = map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT32, kv,
            {512,8*RT,4}, {2048,16384*RT}, {128,4,4}, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (qPk)
            p.mo8 = map<4>(CU_TENSOR_MAP_DATA_TYPE_UINT8, out,
                {32,N,N,4}, {32,32*N,32*N*N}, {32,64,1,4}, CU_TENSOR_MAP_SWIZZLE_32B);
        else
            p.mo8 = map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT8, out,
                {128,N,N}, {128,128*N}, {128,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
    };
    auto &r = b.r;
    projection(r, b.ro, b.weights);
    r.L = n; r.Lp = int(Lp); r.bodyCols = int(T);
    r.tiles = r.bodyTiles = n * int(T);
    r.heads = 4; r.edgeFirst = true; r.pf = 1;
    r.vs = 1.f / 256.f;
    r.v8sc = zs::pow2x2(16.f);
    r.k8tT = int(T); r.k8tOn = r.kv8p = r.v8t = r.v8only = true;
    r.g_gin = b.coeff; r.bc = b.coeff + 32; r.bi = b.coeff + 160;
    r.i8D = pm == 3 ? b.coeff + 288 : nullptr;
    r.dEpsScaled = b.coeff + 416;
    r.e8io = 1.f / 64.f;
    r.e8kg = zs::pow2x2(0.5f / 64.f);
    r.mprod = map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT8, b.prod,
        {N,N,128}, {Lp,plane}, {64,1,128}, CU_TENSOR_MAP_SWIZZLE_64B);
    r.mprodE = map<3>(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b.prod,
        {N,N,128}, {2*Lp,2*plane}, {16,1,128}, CU_TENSOR_MAP_SWIZZLE_NONE);
    // BF16 is the 16-bit transport type. Both kernels decode z as FP16.
    r.mp = map<3>(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b.pair,
        {128,N,N}, {256,256*N}, {64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B);
    r.mpE = map<3>(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b.pair,
        {128,N,N}, {256,256*N}, {64,16,1}, CU_TENSOR_MAP_SWIZZLE_128B);
    r.mwo = map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT8, b.weights + 2 * W,
        {128,128,1}, {128,16384}, {128,128,1}, CU_TENSOR_MAP_SWIZZLE_128B);
    r.mwg = map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT8, b.weights + 2 * W + E,
        {128,128,1}, {128,16384}, {128,128,1}, CU_TENSOR_MAP_SWIZZLE_128B);
    b.rowWb = reinterpret_cast<int8_t *>(b.weights + 384 * 128);
    r.mwb = map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT8, b.rowWb,
        {128,8,1}, {128,1024}, {128,8,1}, CU_TENSOR_MAP_SWIZZLE_128B);

    auto &c = b.c;
    projection(c, b.co, b.weights + W);
    c.n = n; c.T = int(T); c.tiles = r.tiles;
    c.swap = false;
    c.wbKm = reinterpret_cast<const int8_t *>(b.weights + W + 384 * 128);
    c.dSc = b.coeff + 16;
    c.qkvProp = static_cast<uint64_t>(cuda::access_property{});
    c.mp = map<3>(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, b.pair,
        {128,N,N}, {256,256*N}, {64,1,64}, CU_TENSOR_MAP_SWIZZLE_128B);
    CK(cudaDeviceSynchronize());
}

inline void release(Buff &b) {
    if (b.pair) CK(cudaFree(b.pair - 256));
    if (b.ro) CK(cudaFree(b.ro - 256));
    if (b.co) CK(cudaFree(b.co - 256));
    if (b.initPair) CK(cudaFree(b.initPair));
    if (b.prod) CK(cudaFree(b.prod));
    if (b.ovf) CK(cudaFree(b.ovf));
    if (b.weights) CK(cudaFree(b.weights));
    if (b.coeff) CK(cudaFree(b.coeff));
    b = Buff{};
}
