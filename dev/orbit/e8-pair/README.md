# Adjacent native E8 windows on H100 SXM

**Keep T1 for the five-sample case.** The [paired prototype](https://github.com/MatthewCaponi/colabfold-cuda/commit/e87ad529e5af7f5031690a64658ff3b99bfa54da) produced identical bytes and took longer on the two primary synthetic layouts. The application run was skipped. This measures isolated dense FP8 kernels using ordinary launches. It excludes producer overlap, PDL dependencies and end-to-end timing.

A is DUKECHRIS’s [#1530](https://github.com/sokrypton/colabfold-cuda/pull/1530) T1 kernel at [7fb5fbed](https://github.com/sokrypton/colabfold-cuda/commit/7fb5fbeda39e08aad1c180123c351e9f709f8d00). B is the paired kernel, including T1 fallback. Both were selected directly in the same binary with 128 threads and 24,640 shared bytes per block. All four specializations compiled with 80 registers and no spills using nvcc 13.2.86. See [compiler output](raw/build.out.txt) and [GPU details](raw/env.txt).

## Timing

Five samples, ORD0 and gate prefetch enabled. Each time is the median of 32 quartet means for that arm, in microseconds per launch. The change is the median within-quartet percent increase in time from A to B. Positive means slower. Counts are synthetic 32-query subsets.

| Layout | Paired subsets | A (µs) | B (µs) | Change | B wins |
|---|---:|---:|---:|---:|---:|
| Clamped 250 | 246 | 20.9895 | 22.4183 | +6.84% | 0/32 |
| Clamped 251 | 246 | 20.9390 | 22.3813 | +6.84% | 0/32 |
| Clamped 256 | 252 | 21.4523 | 22.9292 | +6.84% | 0/32 |
| Signed 256 | 256 | 21.2652 | 22.6838 | +6.72% | 0/32 |
| Clamped 350 | 346 | 27.1708 | 29.5157 | +8.62% | 0/32 |
| Clamped 351 | 346 | 27.2623 | 29.6007 | +8.47% | 0/32 |

Each of two seeds used 16 alternating ABBA and BAAB quartets, 48 launches per timed group, with 24 warmups per arm and balanced output addresses. CUDA events bracketed groups. We required B to win more than half the quartets with a lower median paired time at both 250 and 251 for each seed before advancing. Both missed. The one-sample 250 case with the same flags favored B by 2.49%, but the production multi-sample dispatch differs. With gate prefetch disabled on both arms the five-sample clamped 250 and 251 differences were +1.58% and +1.35%. Comparing flag settings is exploratory because their order was fixed. These measurements do not isolate the cause of the loss.

## Correctness

Each seed ran 13 layouts with both grid orders and both gate-prefetch settings. Tests compare every FP16 output byte for every sample, check both guard regions, reject nonfinite outputs and check the overflow flag. The harness poisons invalid K/V rows with E4M3 NaN and fills the output buffers with different bit patterns. The signed 256 case starts at −48, has 8,181 valid rows, a pitch of 8,192 rows and 11 padded rows. Its final pair is active. All 10,485,760 output bytes across the five samples matched per setting. This is relative parity with T1 on synthetic inputs. The harness uses the native planner, bias packer and map setup. It bypasses the application's environment dispatch.

## Replay

From this folder, verify the recorded files and recompute all 28 rows with Python 3.10 or later.

```sh
python3 verify.py
```

To rebuild with a Hopper CUDA toolchain and rerun the same cases on an SM90 GPU, use Bash from this folder in the results checkout.

```bash
set -euo pipefail
python3 prepare.py
sha256sum -c raw/source.sha256
bash run.sh 0
for seed in 0x63e8931d 0x12345
do
  ./e8 16 48 "$seed" 2>&1 | tee "$seed.log"
  python3 summary.py "$seed.log"
done
```

[Parity run](raw/run.out.txt) · [First seed](raw/0x63e8931d.out.txt) · [Second seed](raw/0x12345.out.txt) · [Harness](harness.cu.in)
