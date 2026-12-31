# BF16 batched GEMM tile selection on 132-SM Hopper

[Review update](review/README.md) covers the additional exclusion in 838fbb4. The full-job measurements here are from 551b338. The production-selector rerun found no plan changes between those revisions.

On one H100 SXM, the [narrow patch](narrow/experiment.patch) changes three padded matrix widths in the cuBLASLt 13.3.0 sweep. **No score claim.** None of the seven benchmark lengths changed its plan. Of [WARP's 21 C378 lengths](https://github.com/sokrypton/colabfold-agents/tree/main/lengths/c378), only 678 falls in the affected ranges. All timing reductions below use 100 × (1 − enabled time / comparison time). Positive means less time.

## How to read the trials

| Arm | Executable | Environment |
| --- | --- | --- |
| A | [C378](https://github.com/sokrypton/colabfold-cuda/commit/8a83a13f85ff39e8629c2808c54c86d70b07a1da) | Defaults |
| B | C378 + patch in the indicated folder | `AF3_TC16_LT_RECT=1` |
| C | C378 | `AF3_TC16_LT_OFFGRID=2` |
| D | Same binary as B | Defaults |

The [legacy implementation by Fable and Claude](https://github.com/sokrypton/colabfold-cuda/blob/8a83a13f85ff39e8629c2808c54c86d70b07a1da/af3/src/tricontract.cuh#L100-L236) already deals with strips on mapped libraries. C forces the older search on 13.3.0, where the strip detector still returns false. On this build the three changes differ from A and C. The first two recover earlier strip behavior. The exact rectangular cover at 896 is the new choice.

| Padded m | Row stride | A tile | B tile | C tile |
| ---: | ---: | --- | --- | --- |
| 656 | 704 | 336×64 | 168×128 | 336×64 |
| 688 | 704 | 352×64 | 176×128 | 352×64 |
| 896 | 896 | 320×128 | 112×128 | 128×128 |

The first two substitutions keep tile area constant. The tile grid changes from 2×11 to 4×6, reducing the number of times a panel is requested in a simple reuse model. At 896 the 112×128 tile covers the output with 8×7 full tiles. These are geometric observations. The measurements below establish timing, without a claim about memory traffic.

The switch defaults off. On a plan-cache miss it only examines the existing eight-result query. Both header and library must report 130300. The path requires Hopper kernels, 132 SMs, 128 channels, algorithm 66, aligned planes, the tested dimension range and no split K or external workspace. Explicit tile selection, off-grid disable/force and explicit plain-policy settings retain their original behavior. There is no new allocation, timing-based selection or precision change. Hardware other than this H100 SXM remains untested.

All 6,422 outputs across 338 calls in the narrow and fresh series matched their corresponding references byte for byte. These counts include the reference calls. The primary dense trials, controls and other settings are separated below.

## Narrow patch

Full dense 16-bit jobs. Mean warm totals in ms. Each of the A, B and C columns uses eight warm calls across four fresh processes. The last column uses a separate comparison of B to D within the same executable.

| Tokens | A | B | C | vs A | vs C | vs D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 655 | 1,955.63 | 1,932.68 | 1,953.04 | +1.17% | +1.04% | +1.00% |
| 680 | 2,037.88 | 2,021.95 | 2,040.98 | +0.78% | +0.93% | +0.74% |
| 893 | 3,303.89 | 3,263.08 | 3,288.66 | +1.24% | +0.78% | +1.11% |

[All calls](narrow/calls.csv) · [Totals, trunk and call-position effects](narrow/summary.csv) · [All 52 matrix widths](narrow/synthetic.csv) · [Per-event output](narrow/events.csv)

Only three of 52 plans changed in the isolated test, and both input patterns matched at every width. All 96 mirrored blocks at changed widths favored the candidate. Mean isolated times fell 14.07%, 10.83% and 17.82% respectively. These reductions apply to the matrix product alone. All 52 choices stayed identical to A with the switch disabled, the existing off-grid switch at 0 or 2, the tile override at 0, or the plain rule disabled.

### Additional sizes selected after the build

678 comes from WARP's earlier random panel. For three more cases, [draw.py](reproduce/draw.py) takes the minimum SHA-256 of the frozen binary digest, a slash and the length among unused lengths in each affected 16-token interval. See [draw and digest](fresh/draw.txt). These are conditional checks of padding behavior within affected intervals. They do not sample the workload distribution. Each is a separate ABBA, four warm calls per arm.

| Source | Tokens | A ms | B ms | vs A |
| --- | ---: | ---: | ---: | ---: |
| WARP | 678 | 2,032.13 | 2,010.78 | +1.05% |
| Draw | 654 | 1,954.25 | 1,932.68 | +1.10% |
| Draw | 687 | 2,058.43 | 2,039.93 | +0.90% |
| Draw | 882 | 3,263.05 | 3,225.33 | +1.16% |

[Fresh calls](fresh/calls.csv) · [Fresh summary](fresh/summary.csv)

The frozen candidate executable had SHA-256 `27b4c2af3f0f7dad7676166f2972a524b16f1b15cd0ec25dba327b05d643cd59`. The draw used this exact file. The C378 executable had SHA-256 `1545641b4d9cc58f44096fc9b6fe723c214d132d1a7359b0ffaf69af052acc29`.

### Other configurations

Each row compares matched 16-bit settings with a separate ABBA per configuration. Sparse attention and diffusion token merging run separately. The single 8-bit control at 893 is in the raw summary.

| Tokens | Sparse A | Sparse B | ToMA A | ToMA B | Sparse vs A | ToMA vs A |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 655 | 1,825.83 | 1,804.58 | 1,887.78 | 1,869.80 | +1.16% | +0.95% |
| 680 | 1,933.60 | 1,912.85 | 1,982.05 | 1,963.90 | +1.07% | +0.92% |
| 893 | 2,992.63 | 2,947.45 | 3,224.65 | 3,184.48 | +1.51% | +1.25% |

## What was dropped

The [pilot](pilot/summary.csv) lost 1.93% at 1065 and 2.41% at 1341. The [broader rule](broad/experiment.patch) excluded the 272×128 leader family and exact square covers that a 128-wide tile would leave with a partial edge. This also passed up isolated wins at 960 and 1360. In its [synthetic retest](broad/synthetic.csv), timing fell at 36 widths, median 11.70% among those changed, across 18 alternating quartets per width. Yet [31 of 36](broad/choices.csv) matched C, and two of the five remaining choices were unconvincing on the full job. The narrow patch drops all 31 repeats and both uncertain choices.

| Tokens | A ms | Broad B ms | C ms | vs A | vs C | vs D |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 648 | 1,938.50 | 1,916.96 | 1,939.24 | +1.11% | +1.15% | +1.10% |
| 681 | 2,054.06 | 2,035.89 | 2,055.84 | +0.88% | +0.97% | +1.00% |
| 889 | 3,304.18 | 3,264.51 | 3,289.36 | +1.20% | +0.76% | +1.11% |
| 1111 | 5,292.39 | 5,301.00 | 5,359.24 | -0.16% | +1.09% | -0.24% |
| 1163 | 5,901.88 | 5,903.51 | 5,894.36 | -0.03% | -0.16% | +0.14% |

[All broad results and controls](broad/summary.csv) · [Broad calls](broad/calls.csv) · [Pilot calls](pilot/calls.csv) · [Separate CUPTI diagnostics](broad/profile.csv)

One A-versus-D rollback check at 889 has a large diffusion outlier in A (1,226.9 ms on the third call after 812.5 ms on the second). Both calls remain in the table. The rollback check tests equivalence with the switch off. It contributes to none of the reductions above.

The second call in each separate CUPTI diagnostic contains 1,228 launches across the batched BF16 kernel names. At 1,111 the isolated improvement vanished in context (619.39 → 620.67 ms inclusive). At 1,163 the kernels fell from 771.74 to 742.17 ms with little change to overall time. At 889 the corresponding totals were 365.07 → 309.82 ms, versus 342.40 ms in C. The plan change there affects 1,184 of the launches. The 44 smaller-channel launches keep their original tile.

## Separate library check

The [NVIDIA CUDA 13.0 Update 2 component table](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-toolkit-release-notes/index.html) lists nvcc 13.0.88 and cuBLAS 13.1.0.3. A compiler version alone cannot identify the loaded library. I tested the headers and library from `nvidia-cublas==13.1.0.3` with the same 13.2 compiler in the **standalone probe only**. The submitted code [leaves all 52 plans alone](older-library/unchanged.csv) there. In a separate copy of the generated probe I changed both version guards from 130300 to 130100, compiled against those headers, checked the loaded library and ran `AF3_TC16_LT_RECT=1 ./candidate 40 32 21831`. The same three choices changed, all 104 comparisons were exact, and all 96 timing blocks favored them. See [summary](older-library/synthetic.csv) and [event records](older-library/events.csv). This gives a lead for future testing. There is no full-job claim or enablement for that version.

## Method and scope

* Single H100 SXM 80 GB, 700 W limit, driver 595.112.07, nvcc 13.2.86 and cuBLASLt 13.3.0. Clocks were not locked. Some early exploratory timings overlapped CPU compilation. The final narrow comparisons ran after all builds finished. Only one job at a time used the GPU. Small differences and single AB comparisons need caution.
* The [project benchmark](https://github.com/sokrypton/colabfold-agents/blob/main/BENCHMARK.md) uses synthetic tiled inputs. Same C378 and cpp `e846f87bd27301402c6a243a04115c3fa46eabd1`, model pin `98f787eacd6e49cdba88e044622773a8702f03fe`, seed 1, 1,024 rows drawn from 1,025 every pass, 10 recycles, 5 samples × 200 steps, confidence and ranking. All 16-bit jobs use `--approx=2 --no-fp8`. The experiment adds no approximation. No natural-input quality or DockQ claim.
* Each timed process makes three sequential calls. Use fold total for calls 2 and 3. Primary order ABCCBA then CBAABC, same-binary DBBD then BDDB. Repeated calls within a process are related. Single-call tile logs (plus sign for the new choice) and all CUPTI profiles are excluded. A log can list multiple plans from different channel counts. Isolated events and inclusive profiler times cannot be substituted for total time.
* Every ordinary call was checked against a per-case A reference at the file level, including cold and diagnostic runs. [Reference hashes](manifests.csv) cover winner and five samples, both confidence files for each and ranking, 19 files in total. Equality here is limited to the tested data and environment.
* The standalone comparison uses the extracted production selectors and two shifted deterministic input patterns. It checks the full padded allocation. Only the second pattern is timed. The narrow repeat uses 32 alternating ABBA/BAAB blocks of 40 calls per event on each changed width. Config strings list algorithm, tile, stages, custom option, cluster and swizzle.

## Replay

With Python 3.11 or newer in this folder, run `python3 replay.py pilot broad narrow fresh` to recalculate the summary numbers from the per-call tables. To verify the raw narrow events run `python3 reproduce/verify.py narrow/events.csv /tmp/rechecked.csv 17391 32`.

For a fresh run, use two clean checkouts at C378 with the pinned submodule. Apply [the narrow patch](narrow/experiment.patch) to the second checkout. Build with `bash build.sh af3 --incremental --jobs=10 --split-compile=2` on the H100 (the reference build used 12 jobs). In a fresh working directory place the original checkout at `src`, the unmodified executable at `stock` and the patched executable at `tbr`. Copy the files in [reproduce](reproduce) there. Use the project benchmark fixtures at the lengths from [input-hashes.sha256](reproduce/input-hashes.sha256) with the same prefix convention and a local project bundle. The harness expects `inputs/<tokens>` and `weights/af3am-openbind0`. Run `python3 narrow_bench.py` then `python3 fresh_bench.py`. Check the resulting logs with `python3 audit.py narrow_runs reviewed` and `python3 audit.py fresh_runs reviewed_fresh`. For isolated checks run `python3 extract.py src` then `bash confirm.sh` with the patched checkout path in place of `/tmp/g3`. The pilot and broad harnesses record the earlier work separately and use the corresponding patches and executables `br` and `gbr`.
