# C388 dual OPM input and MSA attention V/gate

[WARP requested a device-only draft](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8259925877)
on `warp-hopper` at `c5a4a7be5`. No production includes, launches or defaults change.

`gopm::dualVG` combines `inK8TiledTrans<true>` and `msa8::vgToHeadsK`.
The original dual producer already computes two normalizations from the same
moments. Keep the second rounded FP16 result in a 64 × 64 shared tile with
144-byte pitch. This eliminates a store and a read of `msaatt.ln` for
each eligible call, or `256 * S * n` logical bytes (250 MiB at S=1024,
n=1000). Actual HBM traffic depends on caching.

A CTA covers four tokens and 128 rows in two 64-row halves per token.
It loads each 8 KiB projection matrix once. The 16-byte vector index in
weight row k is XORed with `k & 7` on store and load to avoid row padding.
Keep the four K16 steps in stock order. After the L/R MMAs, reuse the first
LN tile for the V transpose and then the gate writeout. The L/R staging
tile stays live across both halves.

## H100 SXM synthetic comparison

One 80 GB H100 SXM, 132 SMs, driver 595.112.07, NVRTC 13.2,
`sm_90a`, C++17 and `--use_fast_math`. Plain driver launches with
deterministic synthetic inputs and identical weights for each arm.
No model, graph, concurrent work or PDL launch. The times are isolated
kernel times, in microseconds, with S=1024.

| Tokens | Stock pair | Fused | Paired saving | Paired reduction | Wins |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 81.57 | 72.20 | 9.300 | 11.37% | 24/24 |
| 400 | 151.85 | 135.50 | 16.216 | 10.67% | 24/24 |
| 600 | 220.31 | 186.21 | 34.216 | 15.53% | 24/24 |
| 800 | 276.52 | 232.47 | 43.948 | 15.89% | 24/24 |
| 1000 | 333.48 | 274.27 | 59.160 | 17.76% | 24/24 |
| 1200 | 398.38 | 329.47 | 69.120 | 17.33% | 24/24 |
| 1400 | 464.85 | 381.09 | 84.032 | 18.06% | 24/24 |

Each column is a median. Savings use per-pair differences and reductions
use per-pair fractions. Discard two warmups per arm. Alternate AB/BA
(even pair index runs stock first). In warm mode, time four repetitions
between CUDA events and divide by four.

* S=512, n=400/1000/1400 saved 11.412/34.304/37.808 µs, 12/12 wins each.
* Separated control at S=1024, n=400/1000/1400 saved
  21.248/62.800/88.448 µs, 16/16 wins each. Time one kernel per event window
  and sum the two stock windows. Precede **each** kernel in both arms
  with a 192 MiB device memset outside the window. This perturbs the cache
  without guaranteeing eviction or simulating actual intervening work.
* Compare every byte of `Lcg8`, `Rt8`, `vh` and `gate` including specified
  padding with different initial fills and 512-byte end guards. All passed
  before and after timing. Untimed (n,S) checks also passed at (201,129),
  (397,511) and (1001,257).

[WARP counted 22 dual calls and 33 projections](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8259943969)
at 200/400/600 on C384 and 1000 on C388. At 1000, 22 × 59.16 µs suggests
1.30 ms per prediction before overlap if every dual call qualifies at S=1024.
Full prediction timing, activation and byte parity are still open.

## Reproduction

Run from this checkout. Only the Python standard library is needed to
summarize the supplied raw timings.

```sh
cd dev/orbit/lnvg
python3 -B summary.py
```

For a fresh run, use Linux with the CUDA 13.2 toolkit, NVRTC and a
132-SM H100 at device 0. Set `CUDA_HOME` if the toolkit is outside
`/usr/local/cuda` and `NVRTC_LIB` if the loader cannot find `libnvrtc.so`.
Keep Python assertions enabled.

```sh
python3 -B bench.py > /tmp/lnvg.csv
python3 -B summary.py /tmp/lnvg.csv
```

`build.py` extracts device code by line range at C388. Recheck the slices
if rebasing. The combined reproduction script uses the two protocols above.
The machine code of all four kernel text sections matched the timed build
on a local NVRTC 13.2 rebuild.

| Kernel | Registers/thread | Dynamic shared bytes | Active CTA limit per SM |
| --- | ---: | ---: | ---: |
| Dual OPM input | 122 | 30720 | 4 |
| V/gate | 112 | 46080 | 4 |
| Combined | 124 | 56320 | 4 |

No spills in these builds. The active block limits come from the CUDA
occupancy API, independent of measured utilization.

## Host integration notes

* Include `af3/src/gopmin_vg.cuh` after `gopmin.cuh`. Opt in to 56320
  bytes via `cudaFuncAttributeMaxDynamicSharedMemorySize`. Launch 128
  threads with grid `(nPad8 / 4, Sp / 128)` and `gopm::SMEM_DUAL_VG`
  dynamic bytes. Round n to 8 for nPad8 (= ldw) and S to **128** for Sp.
  All pointers are required. V is `[8][ldw][S][8]` with zero padded
  token columns. Gate is `[S][n][64]`.
* Start with ordinary nonfinal MSA blocks k=1,2, half precision, Cm=64,
  eight heads of width eight, single GPU, no sharding or Chai mask.
  Require `opm8Fused && lnAttFuse && fuseVg8`, no blocking, no `use90`
  and unchanged whole rows (`Sc == S`). Keep existing hoist, replay,
  keep and late MSA paths separate.
* Reserve normal `msaatt.vh` and `msaatt.gate` slots across OPM.
  Verify their lifetimes and **recheck** the chunk room estimate with
  these outputs live. Retain the stock path if either side declines.
  If eligibility can change later, restore the original half LN before a
  stock consumer that needs it.
* Pass a completed projection explicitly to `msaAttention`. Skip both
  LN and V/gate, including pointer arithmetic on a missing LN buffer.
  A null `lnGiven` by itself requests another LN.
* Ensure the projection weights are packed and ready before the initial
  prefetch ahead of `PDL_WAIT`. Preserve pack ordering and the producer's
  trigger before the final L/R stores. Check the real PDL and graph path,
  intervening work, dispatch counts, full outputs and fold time separately.
