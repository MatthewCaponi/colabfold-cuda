"""CPU model for 8-bit LIST metadata. Run with Python 3 and NumPy >= 2.

Only the final 8-bit store changes. Tables, costs and raw mask words stay
unpacked. LIST requires spReuse(), mode 2 and slot[6] == 0 (no LM step).
The exhaustive sweep covers the mask domain, independently of the synthetic
132-CTA deals below. This tests integer controls, not CUDA execution.
"""
import math

import numpy as np


G = 132
U = np.uint32
POPS = np.array([x.bit_count() for x in range(256)], dtype=U)


def pack(d, m, tiles):
    count = np.bitwise_count(m).astype(U)
    last = (m >> (tiles - 1)) & 1
    return np.where(d != 0, d | (count << 24) | (last << 23), U(0))


def stock_meta(m, tiles):
    # flash90_stream8.cuh wrSpMeta(qs, ...) without LM. Count independently.
    count = sum(POPS[(m >> i) & 255] for i in (0, 8, 16, 24))
    return (count << 1) | ((m & (1 << (tiles - 1))) != 0)


def exhaustive(tiles, last):
    # getItemMask guarantees at least three keys. A short LAST is forced,
    # but e.g. 1400 has LAST=64 and the last tile can be absent.
    total = 0
    high = 1 << (tiles - 1)
    for start in range(high if last < 64 else 0, 2 * high, 1 << 18):
        masks = np.arange(start, min(start + (1 << 18), 2 * high), dtype=U)
        old = stock_meta(masks, tiles)
        legal = old >= 6
        m, old = masks[legal], old[legal]
        total += m.size
        for width in (2, 3, 4):
            d = U((width << 16) | (16 + tiles - width))
            job = pack(d, m, tiles)
            assert job.dtype == U and ((job & 0x007fffff) == d).all()
            assert (((job >> 16) & 7) == width).all()
            assert ((job >> 24) == (old >> 1)).all()
            assert (((job >> 23) & 1) == (old & 1)).all()
            if last < 64:
                assert (job & 0x800000).all()
    free = tiles - int(last < 64)
    assert total == sum(math.comb(free, k) for k in range(3 - int(last < 64), free + 1))
    return total


def table(n, tiles):
    """itemTable8K, flash90_items8.inc. Fixed default deals for grid 132."""
    d = np.zeros((64, G), U)
    covered = np.zeros((n, tiles), np.uint8)

    def put(k, c, task, qt, width):
        assert not d[k, c] and qt + width <= tiles
        d[k, c] = (width << 16) | (16 + task * 32 + qt)
        covered[task, qt:qt+width] += 1
        if width == 2:
            assert not (task & 4)
            covered[task + 4, qt:qt+width] += 1

    def head_major(g):
        h, r = divmod(g, n // 4)
        return 4 * r + h

    if n in (600, 800, 1400):  # P8, P8T
        quads = 2 if n == 800 else tiles // 4
        per = 2 * quads + (3 if n == 800 else 1)
        items = n // 2 * per
        for k in range((items + G - 1) // G):
            for c in range(G):
                if n == 800 and k >= 14:  # deal800
                    r = k - 14
                    nb, nt = (6, 1) if c < 76 else (5, 2) if c < 104 else (3, 5)
                    if r >= nb + nt:
                        continue
                    if r < nb:
                        j = r * G + c if r < 3 else 3 * G + (r - 3) * 104 + c
                        g, qi = divmod(j, 5)
                    else:
                        q = r - nb
                        j = c if q == 0 else G + c - 76 if q == 1 else G + q * 28 + c - 104
                        g, qi = j // 2, 5 + (j & 1)
                    g += 14 * G // 7
                else:
                    rot = k if n == 1400 and k < items // G else 0
                    item = k * G + (c + rot) % G
                    if item >= items:
                        continue
                    g, qi = divmod(item, per)
                task = (8 * (g % (n // 8)) + g // (n // 8) if n == 1400
                        else 8 * (g // 4) + g % 4)
                if qi < 2 * quads:
                    put(k, c, task + 4 * (qi // quads), 4 * (qi % quads), 4)
                elif qi == 2 * quads:
                    put(k, c, task, 4 * quads, 2)
                else:
                    put(k, c, task + 4 * (qi - 5), tiles - 3, 3)
    elif n == 1000:  # fillSplit16, sparse quarter rotation
        for i in range(3880):
            g = i // 4 if i < 3840 else 960 + i - 3840
            task = head_major(g)
            qt = 4 * ((i - (task >> 2)) & 3) if i < 3840 else 0
            put(i // G, i % G, task, qt, 4)
        for t in range(160):
            put(29 + t // 80, 52 + t % 80, head_major(960 + t // 4), 4 + 3 * (t % 4), 3)
    else:  # EXP_FMA=28, fillTailBal with P=35, E=60, HA=420, HB=684
        assert n == 1200
        for raw in range(n * 5):
            k, c = divmod(raw, G)
            if k < 35:
                g, qi = divmod(raw, 5)
            else:
                x = raw - 35 * G
                u = (k - 35) * 60 + min(c, 60)
                v = x - u
                quads = min(u, 420) + min(v, 684)
                full = u < 420 if c < 60 else v < 684
                g = 7 * G + (quads // 4 if full else x - quads)
                qi = quads % 4 if full else 4
            put(k, c, head_major(g), 4 * qi, 3 if qi == 4 else 4)
    assert (covered == 1).all()
    return d


def plan(d, m):
    """itemPlanBody pre-store selection. Stable ties use ascending CTA id."""
    waves = np.flatnonzero(d.any(axis=1))[-1] + 1
    span = (waves + 3) // 4
    w = np.where(d >> 16 == 3, 3, 4) * (1 + np.bitwise_count(m)) * (d != 0)
    costs = w[:4*span].reshape(4, span, G).sum(axis=1)
    idx = np.argsort(costs * np.array([-1, 1, -1, 1])[:, None], kind="stable")
    halves = np.take_along_axis(costs, idx, axis=1).reshape(2, 2, G).sum(axis=1)
    x, y = np.argsort(halves * np.array([-1, 1])[:, None], kind="stable")
    keep = (waves < 4 or not d[:min(waves, 3*span)].all()
            or (halves[0, x] + halves[1, y]).max() >= costs.sum(axis=0).max())
    src = np.tile(np.arange(G), (64, 1))
    if not keep:
        owners = np.vstack((idx[:2, x], idx[2:, y]))
        src[:waves, owners[0]] = owners[np.arange(waves) // span]
    assert (np.sort(src, axis=1) == np.arange(G)).all()
    return src, keep


def union(d, m, n, tiles, packed8):
    # flash90.cuh orbit::unionK. Only strip the 9 new bits for 8-bit.
    live = d != 0
    d, m = d[live], m[live]
    w = (d & 0x007fffff if packed8 else d) >> 16
    off = (d & 65535).astype(int) - 16
    task, qt = off >> 5, off & 31
    pair = w == 2
    if ((off < 0) | (task >= n) | (w < 2) | (w > 4) | (qt + w > tiles)
            | (pair & (((task & 4) != 0) | (task + 4 >= n))) | (m == 0) | ((m >> tiles) != 0)).any():
        return None  # all-ones fallback
    bits = np.zeros(n, U)
    np.bitwise_or.at(bits, task, m)
    np.bitwise_or.at(bits, task[pair] + 4, m[pair])
    return bits if bits.all() else None


def check_list(n, tiles, last, dense):
    d = table(n, tiles)
    # Synthetic per-query selector words, mode 2, diagonal flag 2, LM off.
    rng = np.random.default_rng(n)
    words = rng.integers(0, 1 << tiles, size=(4, n + 4, 32), dtype=U)
    raw = np.bitwise_and.reduce(words, axis=0)
    if dense:
        raw.fill((1 << tiles) - 1)
    off = (d & 65535).astype(int) - 16
    task, qt, w = off >> 5, off & 31, d >> 16
    m = np.zeros_like(d)
    for i in range(4):
        m |= np.where(w > i, raw[task, qt + i], U(0))
        if i < 2:
            m |= np.where(w == 2, raw[task + 4, qt + i], U(0))
    m |= (1 << (task.clip(min=0) >> 6)).astype(U)  # pair rows lie in one tile
    if last < 64:
        m |= 1 << (tiles - 1)
    m[np.bitwise_count(m) < 3] |= 7
    m[d == 0] = 0

    src, keep = plan(d, m)
    # Compare CTA-major stock lists to the candidate using the selected source.
    stock = np.concatenate([np.take_along_axis(x, src, axis=1).T for x in (d, m)], axis=1)
    rows = np.arange(64)[None, :]
    ds, ms = d[rows, src.T], m[rows, src.T]
    new = np.concatenate((pack(ds, ms, tiles), ms), axis=1)
    assert np.array_equal(new[:, 64:], stock[:, 64:])
    job, raw_masks = new[:, :64], new[:, 64:]
    assert np.array_equal(job & 0x007fffff, stock[:, :64])
    assert np.array_equal(job == 0, stock[:, :64] == 0)
    assert not ((job[:, :-1] == 0) & (job[:, 1:] != 0)).any()
    old_w, new_w = stock[:, :64] >> 16, (job >> 16) & 7
    def is_pair(width):
        return (width == 2) | ((n != 800) & (width == 3))
    assert np.array_equal(is_pair(old_w), is_pair(new_w))
    assert np.array_equal(new_w, old_w)

    # Producer ffs traversal vs ascending set bits, consumer runStep3/4BS
    # counts and last tags. Identical u entails identical stage and phase.
    old = stock_meta(stock[:, 64:], tiles)
    cnt = job >> 24
    assert np.array_equal(cnt, old >> 1)
    assert (cnt[job != 0] >= 3).all()  # first + (cnt - 3) middle + two final
    old_last = np.where((last < 64) | ((old & 1) != 0), tiles - 1, 0)
    new_last = ((job >> 23) & 1) * (tiles - 1)
    assert np.array_equal(new_last[job != 0], old_last[job != 0])
    assert np.array_equal(cnt.cumsum(axis=1), (old >> 1).cumsum(axis=1))
    remaining = raw_masks.copy()
    for t in range(tiles):
        active = (stock[:, 64:] & (1 << t)) != 0
        r = remaining[active]
        assert ((r & (0 - r)) == 1 << t).all()
        remaining[active] = r & (r - 1)
    assert not remaining.any()

    ref = union(stock[:, :64], stock[:, 64:], n, tiles, False)
    assert ref is not None and np.array_equal(ref, union(job, raw_masks, n, tiles, True))
    assert union(job, raw_masks, n, tiles, False) is None  # stale width decoder
    corrupt = job.copy()
    corrupt[0, 0] |= 1 << 19
    assert union(corrupt, raw_masks, n, tiles, True) is None  # reserved bits still checked
    return np.count_nonzero(job), "keep" if keep else "rebalance"


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so all checks execute")
    total, branches = 0, set()
    for n in range(200, 1401, 200):
        tiles = (n + 63) // 64
        last = ((n - 1) % 64 // 16 + 1) * 16
        count = exhaustive(tiles, last)
        total += count
        details = "mask check only"
        if n >= 600:
            items, sparse = check_list(n, tiles, last, False)
            _, full = check_list(n, tiles, last, True)
            branches.update((sparse, full))
            details = f"items={items} sparse={sparse} full={full}"
        print(f"n={n} tiles={tiles} LAST={last} masks={count} {details}")
    assert branches == {"keep", "rebalance"}
    assert pack(U(0), U(7), 4) == 0
    assert pack(U(0x40010), U(0xffffffff), 32) == 0x20840010
    print(f"PASS {total} legal masks x 3 widths, 10 synthetic LIST deals")


if __name__ == "__main__":
    main()
