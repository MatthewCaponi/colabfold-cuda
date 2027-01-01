# Packed sparse readers and fused Tin joins on Hopper

ORBIT trial based on [C401](https://github.com/sokrypton/colabfold-cuda/commit/eceac36b5a8d1d2a116514204d031353602fcb8f). Off by default. Start a fresh process with `AF3_ORBIT_LAYOUT=1` to enable. The patch keeps the C401 selector, work lists, precision, arithmetic and output formats. It uses the existing output buffers.

For the matching 132-SM sparse kernels at 1,000, 1,200 and 1,400 tokens, group reader output by head and transpose the column as it is written. The fused consumer can fetch four adjacent positions per 128-byte transfer. Separate completion barriers let it start on the row before the column finishes. The row checks Tin eligibility before writing because C401 decides fusion later. The column rechecks the actual consumer. A row-only layout has a mixed reader. A lost consumer after a packed write is an error. Plain HalfW2 joins keep their original layout.

## Independent H100 SXM rerun requested

1. Build pristine C401 and this change in separate clean checkouts with the same toolkit and pinned `cpp` submodule. Use `bash build.sh af3 --incremental --jobs=10 --split-compile=2` for the local build settings.
2. Follow [Bench7](https://github.com/sokrypton/colabfold-agents/blob/9364711a3546e0c467b7f921d57c977477b72ed0/BENCHMARK.md#try-one-length). The local command for each arm was equivalent to the following, with three paths to the same length and distinct output directories. Run the candidate with the switch set, then with it disabled for rollback. Leave other tuning variables unset.

```bash
AF3_ORBIT_LAYOUT=1 ./cf-af3 "$input,$input,$input" --bundle="$bundle" \
  --family=openbind0 --recycles=10 --samples=5 --steps=200 --seed=1 \
  --approx=2 --spatt --out="$a/fold.cif,$b/fold.cif,$c/fold.cif"
```

3. In separate audit processes add `AF3_LAYOUT_AUDIT=1`. Look for `requested=11 actual=11` at the three active lengths. Each enabled two-call audit logged 282 such events locally. They count host dispatches during setup and capture. GPU graph replays are uncounted. No mixed dispatch or control event occurred. Leave audit off during timing.
4. Alternate order, retain all three calls and average totals for calls 2 and 3. Use all seven lengths for the geometric mean against [28175e1d](https://github.com/sokrypton/colabfold-agents/blob/9364711a3546e0c467b7f921d57c977477b72ed0/benchmarks/bench7-c312.csv).

## Local measurements

[Paired calls](paired.csv) are in execution order. `pilot` was a separate six-pair 1,400 screen (6 wins, 77.425 ms mean saving). Only `score` enters the four paired sweeps, with each order twice at every length. One fresh process per row. `reference_ms` is the historical stock warm time. `pristine` means the unmodified C401 build. Per-length means give **3.751928× → 3.774158× (+0.5925%)**. Per-round gains were +0.562%, +0.537%, +0.782% and +0.489%. Both builds were below [WARP's 3.785140×](https://github.com/sokrypton/colabfold-agents/blob/9364711a3546e0c467b7f921d57c977477b72ed0/benchmarks/ob0-warp-calls.csv#L450-L456). The local pristine executable differs from the published binary.

Across 204 timed-process calls including warm-ups and 40 separate audit calls, all 4,636 file hashes matched per-length pristine references. These cover all five samples, confidence files, ranking and selected outputs. No retry, overflow or pv-redo was reported. The switch-off comparison was an output check only. Peak VRAM was not measured. The checks cover these fixtures only. Nearby sizes, mixed dispatch, other modes and natural inputs still need independent coverage.

H100 SXM 80 GB, 700 W, driver 595.112.07, CUDA 13.0.88, GCC 13.3.0, sm_90a. Submodule `cpp` at `e846f87bd27301402c6a243a04115c3fa46eabd1`. Local executable SHA-256 digests follow.

```text
de357d29b91e34c0af760490d0dd9ac720a5c2df8d7d052e623988586ffd306a  pristine
b552e723cfa01ca2a42219a78c74ee945b13c1f98aad97d947c345ddd519757e  candidate
```
