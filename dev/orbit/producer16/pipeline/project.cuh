#pragma once

// Dense KR3 projection for one 4-row by 16-key warpgroup. The caller gives
// each warpgroup three private 8 KiB stages and drains their TMA stores.
// sWqkv holds SW128 Q/K/V followed by the GC8 duplicated bias weights.
// sSc contains all 16 prescaled factors, including log2(e) for bias.
template<bool PK,bool SERIAL=false,bool TWO=false>
__device__ __forceinline__ void project(
    const Axis& a, int i, int j, int n, int tiles, uint32_t (&ax8)[4][4],
    float invA, float invB, uint8_t* sWqkv, const float* sSc,
    uint8_t* y0, uint8_t* y1, uint8_t* y2) {
#if RC8_SM90
    namespace gc = rowcol8_90::detail;
    const int tid = int(threadIdx.x), wg = tid >> 7, wiw = (tid >> 5) & 3;
    const int lane = tid & 31, g = lane >> 2, q = lane & 3;
    const bool issuer = (tid & 127) == 0;
    const int row = i + wiw, stride = tiles * 64;
    const int z = (i >> 2) * tiles + (j >> 6), strip = (j >> 4) & 3;
    const uint32_t rl = 16u * wiw + g;
    const uint64_t desc = gc::desc128(gc::su(sWqkv));
    const uint32_t lo = uint32_t(desc), hi = uint32_t(desc >> 32);
    int32_t acc[64], ab[4];
    auto pair8 = [](int32_t x, int32_t y, float s) __attribute__((always_inline)) {
        uint16_t out;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;"
            : "=h"(out) : "f"(float(x) * s), "f"(float(y) * s));
        return out;
    };
#pragma unroll
    for (int k = 0; k < 4; ++k) gc::fenceR4(ax8[k]);

    gc::wgFence();
    gc::chainS8_128(acc, ax8, lo, hi);
    gc::wgCommit();
    gc::wgWait0();
    gc::fenceS64(acc);
    {
        // Q either interleaves four heads in each 128-byte row or has
        // four independent 32-byte planes, each spanning all four warps.
        constexpr uint32_t pitch = PK ? 32u : 128u;
        const uint32_t sw = PK ? ((rl >> 2) & 1u) : (rl & 7u);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float sa = invA * sSc[h], sb = invB * sSc[h];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int b = 4 * h + m;
                const uint32_t off = pitch * rl + 2u * q +
                    (((PK ? 2048u : 32u) * h + 8u * m) ^ (sw << 4));
                const uint16_t u = pair8(acc[4*b], acc[4*b+1], sa);
                const uint16_t v = pair8(acc[4*b+2], acc[4*b+3], sb);
                *reinterpret_cast<uint16_t*>(y0 + off) = u & 0xfcfcu;
                *reinterpret_cast<uint16_t*>(y0 + off + 8u * pitch) = v & 0xfcfcu;
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        gc::barSync(1 + wg);
        if (issuer) {
            if constexpr (PK) gc::tma4Store(&a.Q, gc::su(y0), 0, j, i, 0);
            else gc::tma3Store(&a.Q, gc::su(y0), 0, j, i);
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
    }

    gc::wgFence();
    gc::chainS8_128(acc, ax8, lo + (16384u >> 4), hi);
    gc::wgCommit();
    gc::wgWait0();
    gc::fenceS64(acc);
    if constexpr (SERIAL) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        gc::barSync(1 + wg);
    }
    {
        // Each warp owns a contiguous 512-byte SW32 fragment of K per head.
        const uint32_t sw = ((rl >> 2) & 1u) << 4;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float sa = invA * sSc[4+h], sb = invB * sSc[4+h];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int b = 4 * h + m;
                const uint32_t off = h * 2048u + rl * 32u + ((8u * m + 2u * q) ^ sw);
                const uint16_t u = pair8(acc[4*b], acc[4*b+1], sa);
                const uint16_t v = pair8(acc[4*b+2], acc[4*b+3], sb);
                *reinterpret_cast<uint16_t*>(y1 + off) = u & 0xfcfcu;
                *reinterpret_cast<uint16_t*>(y1 + off + 256u) = v & 0xfcfcu;
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        gc::barSync(1 + wg);
        if (issuer) {
            if (i < n && j < stride)
                gc::tma4Store(&a.K, gc::su(y1), 0, strip, 8 * z, 0);
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
    }

    gc::wgFence();
    gc::chainS8_128(acc, ax8, lo + (32768u >> 4), hi);
    gc::wgCommit();
    gc::wgFence();
    gc::chainS8_8(ab, ax8, lo + (49152u >> 4), hi);
    gc::wgCommit();
    gc::wgWait1();
    gc::fenceS64(acc);
    if constexpr (TWO) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
        gc::barSync(1 + wg);
    }
    if constexpr (SERIAL) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
        gc::barSync(1 + wg);
    }
    {
        // PRMT preserves the stock order of key pairs (g, g+8). Each
        // 128-byte strip covers eight channels of one warp's row.
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float sa = invA * sSc[8+h], sb = invB * sSc[8+h];
            uint32_t v[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int b = 4 * h + m;
                const uint16_t x = pair8(acc[4*b], acc[4*b+1], sa);
                const uint16_t y = pair8(acc[4*b+2], acc[4*b+3], sb);
                v[m] = __byte_perm(uint32_t(x), uint32_t(y), 0x5140u) & 0xfcfcfcfcu;
            }
            const uint32_t dst = gc::su(y2) + h * 2048u + (lane >> 3) * 512u
                               + wiw * 128u + (lane & 7) * 16u;
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};"
                         :: "r"(dst), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        gc::barSync(1 + wg);
        if (issuer) {
            if (i < n && j < stride)
                gc::tma4Store(&a.V, gc::su(y2), 0, strip, 32 * z + 16, 0);
            asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        }
    }

    gc::wgWait0();
#pragma unroll
    for (int k = 0; k < 4; ++k) gc::fenceR4(ax8[k]);
    gc::fenceS4(ab);
    // The duplicated GC8 weights give one head per lane within a quad.
    // Gather adjacent keys into aligned 32-bit stores in either orientation.
    const float bs = sSc[12 + q];
    const uint16_t x = __half_as_ushort(__float2half_rn(float(ab[0]) * (invA * bs)));
    const uint16_t y = __half_as_ushort(__float2half_rn(float(ab[2]) * (invB * bs)));
    const uint32_t me = (j + g < n ? uint32_t(x) : 0u)
                      | (j + g + 8 < n ? uint32_t(y) << 16 : 0u);
    const int h = lane >> 3, k = lane & 7, src = (k & 3) * 8 + h;
    const uint32_t u = __shfl_sync(~0u, me, src);
    const uint32_t v = __shfl_sync(~0u, me, src + 4);
    const uint32_t both = k < 4 ? ((u & 0xffffu) | (v << 16))
                                : ((u >> 16) | (v & 0xffff0000u));
    if (row < n && j < stride)
        *reinterpret_cast<uint32_t*>(a.bias + (size_t(h) * n + row) * stride + j + 2*k) = both;
#endif
}
