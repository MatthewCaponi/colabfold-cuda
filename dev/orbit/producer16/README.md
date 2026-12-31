# 16×16 dual-axis KV8P producer on H100 SXM

[WARP asked](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8247277918) whether the [16-key reader](../vstrip) makes a fused producer worthwhile. **None of these four implementations met the producer time threshold.** Every measured paired block favored the stock two-kernel path. This is an isolated dense 8-bit screen on synthetic inputs at 8af2e7368513ce9e0c5496d3bdd8c9d25542e411. It gives no full prediction time.

| Producer change vs same-build stock | 800 | 1,000 | 1,200 |
|---|---:|---:|---:|
| Serial row stores | +12.03% | +10.11% | +5.55% |
| Three row stages with both operands live | +31.66% | +28.38% | +25.48% |
| Prefetch pair | +10.35% | +9.41% | +7.46% |
| Prefetch product | +10.64% | +10.67% | +9.44% |

Positive means slower. [Paired results](summary.csv) separate PM2 and PM3, include both seeds and show the two timings of the 1,000 BT=1 control. Selecting the best observed implementation at each length still costs 43.5, 60.0 and 50.3 µs respectively in paired median producer time. At 1,000 the pair-prefetch version adds another 2.45 µs (+0.42%) on the column reader. The median change of the sum is +63.2 µs. Medians do not add exactly.

## What was timed

* Stock uses the original `tout90::toutGin90K` (3 warpgroups, HACC, TG_OPT, NE, SP=2) followed by `rowcol8_90::detail::ginColOnly90K8<true,false>` (4 warpgroups). Both use 132 CTAs. No row-reader overlap, graph capture or column grid cap. This gives the proposed fusion the opportunity to save the entire second read.
* Each fused CTA has 4 warpgroups, 512 threads, 232,448 B shared and a 16×16 spatial tile. It loads the original pair and product, computes the gate, output projection, residual and both normalizations, and writes the updated FP16 pair. A 15+1 pair layout lets each warp read a column from shared memory after updating a row. The two reductions preserve their separate floating-point summation orders. [build.py](build.py) extracts the arithmetic from the pinned sources.
* Each axis emits all four heads of Q, K, V and bias. The timer includes weights, both projections, exchange, synchronization, padding and all output stores. The K and strip V maps each transfer 8 KiB per warpgroup per axis. The kernel keeps the physical order inside each V vector. The 2 KiB of constant rows per V box are initialized in shared memory by both readers. They have no global producer stores.
* The [first build](baseline) compares stock (arm 0), reuse of one 8 KiB buffer for the row stores (1) and concurrent live row and column operands with separate output stages (2). The latter spills 76 or 88 B per thread in the build log. [The second build](pipeline) compares stock (0), loading the next pair during the column projection (1), and loading the next product during that projection (2). Both prefetch paths and the initial serial variant have zero spills. All fused kernels use 128 registers. These tests do not isolate a single cause of the loss.

## Checks and samples

The [harness](producer.cu) uses the same seeded [weights and inputs](setup.h) for every arm, restores the pair snapshot outside each timed call, and checks the pair, both Q/K/V/bias buffers including KV padding, guards and overflow. It compares every byte against stock with only the known V permutation. Both arms also feed a real 1,000-token BT=1 reader using the matching column buffers, with a separate event interval, full output comparison and NaN check. There is no repeat of the reader sweep. Seeds 562 (untimed), 1442 and 1443 passed. Validation follows each timed arm, including its last call.

H100 SXM, 700 W limit, CUDA 13.2, sm_90a. The modes are byte products in E4M3 (PM2) and scaled signed INT8 (PM3), both KR=3. Q is compact at 800 and head-packed for the other lengths. Per mode, length and timed seed, each build runs 12 blocks of three arms in rotating order followed by the reverse order. Each arm averages 8 CUDA-event timings. Each block yields one pair per candidate by averaging each arm's two measurements. Percentages are the median of 100 × (candidate / stock − 1) over 48 blocks per length with equal weight for PM2 and PM3. This is a screen of the two selected modes, independent of their frequency in a full run.

[First raw results](evidence) · [Prefetch raw results](prefetch)

## Reproduction

From a clean checkout of this branch, run these commands in this directory. The first command regenerates the reader header in the sibling directory, checks both input manifests and creates fresh working directories. The second rebuilds the checked-in summary from the evidence.

```sh
python3 prepare.py
python3 analyze.py
```

For fresh timings on an isolated H100 with CUDA 13.2, nvcc and libcuda, run the following. The scripts write into the new working directories. To analyze those measurements, put the logs, CSVs and done markers in separate copies of the evidence directories alongside a copy of analyze.py.

```sh
(cd fresh-baseline && bash run.sh >log 2>&1)
(cd fresh-pipeline && bash run.sh >log 2>&1)
```
