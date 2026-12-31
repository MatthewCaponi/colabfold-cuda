# Native cuBLASLt 13.3.0 check of [8af2e7368](https://github.com/sokrypton/colabfold-cuda/commit/8af2e7368513ce9e0c5496d3bdd8c9d25542e411)

[WARP requested](https://github.com/sokrypton/colabfold-cuda/pull/1923#issuecomment-8246631648) a native test of the integrated switch. One 132-SM H100 SXM, 700 W, driver 595.112.07, nvcc 13.2.86, cuBLASLt header and runtime both 130300. The checkout used cpp e846f87bd27301402c6a243a04115c3fa46eabd1. This run covers 13.3.0 only.

## Full application

One build, dense 16-bit project benchmark, R10 S5 T200, seed 1, approx 2. A leaves `AF3_TC16_LT_RECT` unset. B sets it to 1. C explicitly sets it to 0 for the rollback check. Only B should activate this rule on 13.3.0.

| Tokens | Matrix width | Tile A → B | Mean A (ms) | Mean B (ms) | Reduction | Faster pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 655 | 656 | 251 → 197 | 1956.3000 | 1937.1750 | 0.978% | 4/4 |
| 680 | 688 | 255 → 201 | 2042.9625 | 2026.8875 | 0.787% | 4/4 |
| 896 | 896 | 248 → 165 | 3305.3625 | 3265.7625 | 1.198% | 4/4 |

The [trace runs](plans.csv) use separate processes from timing. Each changed width gets two groups of timed processes, ABBA then BAAB. Each process makes three calls. [All calls](calls.csv) are retained and the [summary](summary.csv) averages calls two and three, eight samples per setting. Percentages are 100 × (1 − B / A) on warm mean total time. The measurements share one GPU, making them a check of this build and these inputs.

At each length, every adjacent pair of processes favored B on both warm total and trunk time. The other contraction's tile stayed at 251, 255 and 20, respectively. C reproduced the default ordered traces. All 95 completed calls (23 traced and 72 untraced) matched the per-length reference across all 19 output files, 1,805 file hashes in total. The executable SHA-256 was `cc3457f73e01adade1d4e2883aa6a8830f0e5a67681550bd0a22c5ecbb418a10`.

All seven scored lengths preserved the same ordered trace and output with the switch on and off. At 200 and 400 there were no tc16 Lt entries in either arm. An initial validator expected a trace at 400 and stopped before hashing that call. I allowed an empty trace there and resumed at 400, retaining all 11 prior complete checks. The table excludes the incomplete trace. No timed run was repeated. These gains apply to the three off-grid examples only.

## Isolated selector

The harness extracts the integrated helpers and cached BF16 selector into a separate namespace and uses the [original probe](../reproduce/probe.cu) with C378 as the reference. With the switch enabled, all 52 plan pairs reproduced [the reviewed patch](../review/summary.csv). The only differences from C378 were widths 656, 688 and 896. The replacement custom options were 2, 2 and 0, respectively. All satisfied `(custom & 4u) == 0`. All 104 byte comparisons passed on two synthetic input patterns. The second pattern was timed after warmup. All 96 alternating blocks favored the integrated opt-in. These isolated timings exclude plan setup.

The [guard runs](guards.csv) compare the two selectors under identical settings without timing. Unset and RECT=0 leave all other settings at defaults. The last four cases set RECT=1 alongside the named override. All six cases kept the reference plan at all 52 widths. See [version checks](checks.txt), [events](events.csv) and [isolated timing summary](synthetic.csv).

## Replay

Run `python3 check.py` here with Python 3.11 or newer. It verifies the recorded measurements, traces and manifest references. The [output hashes](outputs.csv) contain one reference per length. The [job harness](port.py) hashes every emitted file and stops on any mismatch.

To repeat on the same stack, use a clean working directory with the pinned checkout at `src` and its pinned submodule. Build in that checkout with `bash build.sh af3 --incremental --jobs=12 --split-compile=2`. Use the [same fixture convention](../README.md#replay) and [input hashes](input-hashes.sha256). Place `port.py` next to `src` and run `python3 port.py`.

For the isolated test, use a disposable environment with the integrated checkout at `/tmp/src`. In `/tmp/orbit` place [confirm.py](confirm.py), [recheck.sh](recheck.sh) and [probe.cu](../reproduce/probe.cu). Generate `select.inc` there by running [extract.py](../reproduce/extract.py) with a clean [C378](https://github.com/sokrypton/colabfold-cuda/commit/8a83a13f85ff39e8629c2808c54c86d70b07a1da) checkout as its argument. Clear previous AF3 settings and run `bash recheck.sh`.
