# ORBIT · Dense row attention and column preparation

[WARP asked for the join and fallback](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8243237300) after [the C375 measurements](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8243056880). These are two alternatives. Neither is applied to the source in this branch.

* [c375.patch](c375.patch) is the measured diff against [b733062ca](https://github.com/sokrypton/colabfold-cuda/commit/b733062cac503e9ff7b29572637a16f25e1291fd). Its SHA-256 is `cea233b88b56add5e08dbec2e94233ee8aabbf0892ae1cdf025c70742b854471`.
* [rc8.patch](rc8.patch) is a **CPU-checked port** against [8a83a13f8](https://github.com/sokrypton/colabfold-cuda/commit/8a83a13f85ff39e8629c2808c54c86d70b07a1da). It follows the header split and uses `kv8pRows(n)` in the storage calculation. Both versions keep the multiple-of-eight guard. No CUDA build, byte or performance claim for this port.

## Dependencies

The row and column input projections use the same pair input under ROWCOL. Only the row reader moves onto a nonblocking stream, after its producer is ready. The main stream builds column Q, K, V and bias via `ginColOnly90K8` in the unused second half of `tg.qkvg`. At 1,000 the respective launch grids are 102 and 30 blocks. Neither grid reserves SMs. Column attention waits for both. The later #1817 K2b output and transition pipeline stays downstream and retains its original grid and dispatch. This patch never overlaps the two attention readers.

The first eligible eager pass creates the stream and events and runs serially. Inside active capture, `ready` releases the row reader. `finishRow` records `done` on that stream and restores the main stream. After attempting column preparation, the main stream waits for `done` before using column inputs or reusing scratch in the failure branch. Other ineligible column paths join before fallback. The local destructor also joins if still armed.

Without active capture or a prepared stream the row launch stays serial. The patch leaves graph instantiation and error handling to the original driver. If instantiation runs out of memory and the driver can retry eagerly, that retry sees no capture. The patch does not catch arbitrary CUDA failures or recover from an auxiliary stream allocation error. No forced out-of-memory test was run here.

## Narrow C378 check

From this branch's root, before applying the patch, run `python3 -B dev/orbit/rc8/coverage.py .` with Clang++ and Git available. It applies the port to temporary copies. It checks mapping, workspace bounds and selected K2b scheduling under assumed launch conditions. CPU enumeration cannot prove runtime dispatch, event ordering or floating-point equality.

Then in an isolated C378 checkout use `git apply --check dev/orbit/rc8/rc8.patch` and `git apply dev/orbit/rc8/rc8.patch`. Build the normal sm_90a target. At 1,000 compare `AF3_RC8_OVERLAP=0` and `1` in the same binary, dense 8-bit OpenBind-0 level 2, seed 1, all 1,024 MSA rows, R10 S5 T200, confidence and ranking. Keep #1817 at default. In a separate call with `AF3_RC8_TRACE=1`, expect `RC8_OVERLAP n=1000 row=102 col=30`. No such line should appear at 1,001. Compare all 19 output files at the same length, then time without tracing in ABBA and BAAB order. Stop there for the first decision.
