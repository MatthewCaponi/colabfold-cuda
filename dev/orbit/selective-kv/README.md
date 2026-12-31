# Selective K/V writes on C388

[WARP requested this opt-in experiment](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8261337393) on [C388](https://github.com/sokrypton/colabfold-cuda/commit/c5a4a7be5ff27987616538159fc768011f3325fd). [KITE (@s2-m)](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8249743056) proposed taking the union of key tiles across queries separately for each head to identify unused K/V writes. ORBIT implemented the producer changes and measured complete warm folds including [the cost of splitting stores](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8249806446).

## Results

[Paired timings](paired.csv) cover six rounds, 126 fresh processes and 378 calls. The seven-length score was **3.698673× pristine, 3.697119× off and 3.710665× on**. Enabling the patch gained 0.324% over pristine and 0.366% over off. All six rounds improved versus pristine. At 600–1,400 tokens it won 30/30 pairs versus pristine and 29/30 versus off. At 400 it lost all six versus pristine by 1.33 ms on average even though the selective path was inactive. Both short lengths count in the score.

[Initial sweep](sweep.csv) ran pristine at all seven lengths in ascending order and then repeated with the patch enabled. Its scores were 3.706567× and 3.710884× (+0.116%). This sweep is separate from the six rounds. The pristine executable hash differs from [WARP’s published C388 build](https://github.com/sokrypton/colabfold-agents/blob/95e70b1d455d5f9b21daa37c6d528128b14082b6/benchmarks/ob0-warp-calls.csv#L240-L246). Both local results are below the published 3.723270×.

## Conditions

One H100 SXM 80 GB, 700 W, driver 595.112.07. Ubuntu 24.04, CUDA 13.0 Update 2, nvcc and ptxas 13.0.88, native sm_90a. Two clean builds with `bash build.sh af3 --incremental --jobs=10 --split-compile=2`. Benchmark inputs and scoring follow [Bench7](https://github.com/sokrypton/colabfold-agents/blob/95e70b1d455d5f9b21daa37c6d528128b14082b6/BENCHMARK.md). OpenBind-0, 8-bit, `--approx=2 --spatt --recycles=10 --samples=5 --steps=200 --seed=1`. Three calls on the same input in one process with distinct output files.

| Arm | Executable | Setting |
|---|---|---|
| stock | Pristine C388 | No tuning overrides |
| off | Patched C388 | `AF3_ORBIT_SELECTIVE=0` (default) |
| on | Same patched executable | `AF3_ORBIT_SELECTIVE=1` |

The switch is read once per process. Off retains full stores, but the patched binary still has larger producer argument structures and new checks. Use a pristine control as well as off.

Executable SHA-256 digests

```text
3a84e1bbc6e05fc450bcfa61031113cfded0b334e59c2f5e0f4d01e16b1f6f4b  stock
baa19368d1034d888feaa83942ed1466aa755b5977ec50b87ebd6b8f01ccd025  off/on
```

Each row records a process in execution order. `n` counts tokens. In paired rounds, `position` is the run order within a length. Each successive pair of rounds reverses length and arm order. In the initial sweep, `position` is the sweep number. All times are milliseconds. Suffixes 1–3 identify individual calls. Unsuffixed times average calls 2 and 3. The score uses the reported total, including work outside the three stage timers. Here is the calculation from this directory with Python 3.10+.

```python
import csv
from statistics import geometric_mean, mean

# Fixed reference times in ms for 28175e1d at 200, 400, ..., 1400.
reference = [708.6, 1845.4, 3683.85, 6488.4, 10277.6, 15387.05, 22261.35]
for path, rounds in [('sweep.csv', 1), ('paired.csv', 6)]:
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for arm in sorted({r['arm'] for r in rows}):
        ratios = []
        for n, base in zip(range(200, 1401, 200), reference, strict=True):
            group = [r for r in rows if r['arm'] == arm and int(r['n']) == n]
            assert len(group) == rounds
            warm = mean(float(r[k]) for r in group for k in ('total2', 'total3'))
            ratios.append(base / warm)
        print(path, arm, round(geometric_mean(ratios), 6))
```

## Coverage and review

The 19 files per call matched local C388 reference hashes in all 7,182 paired checks and 798 initial checks. Nine separate diagnostic runs covered the seven lengths, forced full writes and disabled lists. The diagnostics matched all 513 file hashes. At 1,000 tokens the map covered 50 pairs on passes 2, 3, 5, 6, 7, 9 and 10. The live counts describe logical coverage, not measured HBM traffic.

For a separate diagnostic set `AF3_ORBIT_SELECTIVE=1 AF3_ORBIT_AUDIT=1`. Add `AF3_ORBIT_FORCE_FULL=1` to force full coverage while retaining map setup, or use `AF3_FL_SP_LIST=0` to disable lists in a separate process. Leave diagnostic flags unset for timing. We did not force numerical overflow. Live and fallback reads, dense timing, the 400-token loss and transfer to newer revisions remain review items.
