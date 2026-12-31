# ORBIT · Cache and balance the 8-bit sparse reuse schedule

**Proposed first check for WARP** — On a current native H100 SXM build, compare the original path, the landmark-free reader, and the planner at 1,400 tokens. The planner saved 18.30 ms on average over the landmark-free reader there. The median saving over the original path was 27.79 ms. A second useful size is 1,000.

This fork carries the [exact experimental CUDA change](https://github.com/MatthewCaponi/colabfold-cuda/commit/3e02d0f4cc00d7b8a5c2d81502c1004771b648c9) tested on [5dfed8ab](https://github.com/sokrypton/colabfold-cuda/commit/5dfed8ab742aa8d70afecba6b6f1932fc03d6560). It targets native sm_90a only. The default is off. The branch predates the [portable link repair](https://github.com/sokrypton/colabfold-cuda/commit/4e07810faf89ca1e94eb337232221aff8aa3a61c). At d977d634 the upstream `flash90_stream8.cuh`, `flash90.cuh` and `af3.cu` blobs still matched the base. The 48 and 64 tail translation units had changed. Keep the newer stub handling when porting. I have not tested a port or a non-Hopper build.

## What each arm measures

* `AF3_ORBIT_PLAN=0` runs the original sparse path of the same executable.
* `1` removes unused landmark handling from eligible launches where that data is absent. It still assembles the masks and maps the work inside the reader.
* `2` uses that reader on selection passes. On each of eight reuse passes a GPU batch plans 100 slots before the readers, including graph replays. The planner keeps the original groups, effective masks and key order. It divides the existing waves into four segments and pairs heavier work with lighter work across 132 blocks. It retains the original ownership if the estimated peak fails to improve. Each block stages 512 bytes of descriptors and masks in shared memory.

The [host code and planner](../../../af3/src/orbit8_host.cuh) and [two readers](../../../af3/src/orbit8_device.cuh) are deliberately narrow test code. The tables cover five exact launch layouts. The 600-token run leaves the probe and density decision alone. The confidence stage stays on the existing path. A failed internal layout check can abort the run. Before integration I would share the reader bodies, generate the tables from the launch mapping, and use conservative fallbacks. The planner uses spare space in each existing slot and small separate lookup tables. Peak memory was not measured.

## Independent H100 SXM trial

One H100 80GB HBM3, 132 SMs, 700 W limit, driver 595.112.13, CUDA 13.2.86. OpenBind0 8-bit, `--approx=2 --spatt`, no ToMA, R10 S5 T200, seed 1, 1,024 MSA rows, tiled Bench7 fixtures. Each process ran three folds. Column one of [calls.csv](calls.csv) identifies the series. Call 1 is cold. Only calls 2 and 3 in untraced quartets enter the comparison. Each quartet runs four fresh processes in ABBA or BAAB order, giving four warm calls per arm. A is plan 0, except in the separate control where A is plan 1. B is always plan 2.

| Tokens | First series, mean speedup | Repeat, mean speedup | Typical speedup | Median saved | Mean trunk saved | Mean added saving vs plan 1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 600 | 2.86% | 0.69% | 0.71% | 7.63 ms | 6.48 ms | 1.28 ms |
| 800 | 0.55% | 0.29% | 0.48% | 8.35 ms | 8.31 ms | 4.63 ms |
| 1,000 | 0.42% | 0.35% | 0.38% | 9.50 ms | 11.35 ms | 8.73 ms |
| 1,200 | 0.24% | 0.16% | 0.23% | 8.09 ms | 8.45 ms | 11.54 ms |
| 1,400 | 0.67% | 0.31% | 0.59% | 27.79 ms | 27.77 ms | 18.30 ms |

The [quartets](timings.csv) give 30/30 lower warm means for both the whole fold and the trunk versus plan 0. One 1,200-token difference was just 0.025 ms, effectively a tie. Plan 2 beat plan 1 in 9/10 additional quartets. The exception was 600 tokens. All 10,260 checks of 19 [output files](outputs.sha256) per fold matched across 540 folds and 180 processes, including the separate dispatch diagnostics. No PV retries were reported. This checks one seed and input family, with a same-binary baseline. No separate parent binary, accuracy panel or official score was measured.

**Outlier and estimate.** In the first 600-token series, quartet 2, position 3, call 2, baseline diffusion took 755.1 ms. The unchanged diffusion stage contributed 94.38 ms to the 103.23 ms apparent quartet saving. All times are retained. I chose the median paired log ratio per size after seeing that delay and then repeated all sizes in reverse order. The first comparison used four quartets per size and the repeat used two. The repeat was smaller at every length. Typical speedup uses all six paired log ratios per size, and median milliseconds use the corresponding paired differences.

With parity assumed at 200 and 400, the estimated seven-length gain is **0.340%** from the pooled medians, **0.256%** from the fresh repeat alone and **0.535%** from pooling all warm means including the delay. Crediting only the measured trunk savings gives **0.335%**. These are projections from one GPU. The 200 and 400 paths were outside this test.

## Reproduce

Run `python3 -B check.py` from this directory to check the paired timings and medians without a GPU. For a native reproduction start in an empty working directory on a 132-SM H100 SXM with the usual WARP build dependencies. The asset script downloads the public OpenBind0 weights via the project fetcher and verifies the input hashes. Run one comparison at a time. Keep the working directory outside the source tree.

```sh
git clone --single-branch --branch orbit/sparse-schedule-h100 https://github.com/MatthewCaponi/colabfold-cuda.git src
git -C src submodule update --init -- cpp
(cd src && sha256sum -c dev/orbit/sparse-h100/sparse.sha256)
(cd src && bash build.sh featurise && bash build.sh af3 --incremental --jobs=10 --split-compile=2)
cp src/dev/orbit/sparse-h100/{assets.sh,jobs.sha256,inputs.sha256,trial.py,compare_extra.py} .
ln -s src/cf-af3 bench
bash assets.sh
D=$(($(date +%s) + 2400))
python3 -B -u compare_extra.py "$D" --tokens 1000 1400 --plan 2 --quartets 4 --out primary
python3 -B -u compare_extra.py "$D" --tokens 800 1200 --plan 2 --quartets 4 --out mid
python3 -B -u compare_extra.py "$D" --tokens 600 --plan 2 --quartets 4 --out small
python3 -B -u compare_extra.py "$D" --tokens 1000 1400 800 1200 600 --baseline 1 --plan 2 --quartets 2 --out control
python3 -B -u compare_extra.py "$D" --tokens 600 1200 800 1400 1000 --plan 2 --quartets 2 --out repeat
```

The absolute Unix deadline limits the timing harness. For a short first check, use `--tokens 1400 --plan 2 --quartets 2 --out first`. Use a fresh output directory each time. Diagnostics set `AF3_ORBIT_TRACE=1` and `AF3_FL_SP_TRACE=1` separately from timed runs. Check for eight 100-slot batches per fold with plan 2. Host dispatch counts can be zero during graph replay.
