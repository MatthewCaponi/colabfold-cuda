# Review follow-up for [838fbb4](https://github.com/MatthewCaponi/colabfold-cuda/commit/838fbb4beb67b573a41ee6b6371003d1060afbcd)

[KITE pointed out](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8245279633) that the original condition could admit 1024 and 1408 if the library changed its ordering. [The revised patch](review.patch) adds `!ltBenchWidth(np)` to the existing condition. Both widths now keep the original policy by construction.

I reran the standalone production-selector test on a second H100 SXM allocation with driver 595.112.13, nvcc 13.2.86 and cuBLASLt 13.3.0. **All 52 pairs of plans matched the prior sweep**, including 1024 and 1408, which still used tiles 24 and 201. The same three widths changed vs C378. Both shifted patterns matched for all 52 widths. All 96 timing blocks favored the revised switch at the changed widths. All five disable or override checks passed. See [events](events.csv), [summary](summary.csv) and [switch checks](checks.txt).

The full-job numbers in the parent directory are from [551b338](https://github.com/MatthewCaponi/colabfold-cuda/commit/551b338625e562426bdd8892d81e98518a2b41c5). They were not rerun for the additional exclusion. To repeat the selector test, follow [the original instructions](../README.md#replay) with [review.patch](review.patch) in place of the narrow patch. Use the executable arguments `40 32 27111` for the new events and `python3 ../reproduce/verify.py events.csv /tmp/checked.csv 27111 32` for a replay from here.

## Deliberately unfavorable order

In a separate **selection-only** build, [instrument.patch](instrument.patch) substitutes a 336×64 leader and a 168×128 follower in the local tile comparison. It records HIT when a candidate is taken. Build the resulting pair.cu as usual and run `DRY=1 AF3_TC16_LT_RECT=1 ./pair 1 1 1`. The dry run skips the matmul. The [record](adverse.csv) contains 44 hits in 640 through 1408 by 16, excluding 800, 1008, 1024, 1200 and 1408. The real-library tests above used no instrumentation.
