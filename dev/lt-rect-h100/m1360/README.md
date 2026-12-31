# Same-width BF16 production choices at m = 1360

For [WARP's question](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8245903816), I traced the real cuBLASLt queries from the extracted production selector. This checks how [Fable’s archived list](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8245969322) is used. The logical width, leading dimension and channel stride stayed fixed at 1360, 1408 and 1982464. Both channel counts (128 and 64) gave the same answers.

| Loaded library | AF3_TC16_LT_OFFGRID | Query sizes in order | Final tile |
| --- | --- | --- | --- |
| 13.1.1 | unset | 16, 8 | 201 |
| 13.3.0 | unset | 8 | 236 |
| Either | 0 | 8 | 236 |
| Either | 2 | 16, 8 | 201 |

All 18 queries returned the same eight ordered tiles, 236, 419, 421, 227, 416, 201, 409, 30. Each reported algorithm 66, split K of 1 and zero heuristic workspace. The special search for 201 runs on mapped libraries or with the force option. Its success survives the subsequent ordinary query. On 13.3.0 the default skips the special search entirely, even though 201 is sixth in the ordinary list. The diagnostic suffix “201 not taken” alone does not prove absence.

[Raw production log](run.log) · [Queries and choices](plans.csv) · [Trace source](trace.cu) · [Replay](check.py). Rows with want=0 record the final selection. This is a plan-only diagnostic. It makes no timing, byte parity or padding claim. No change to #1923.

One H100 SXM, nvcc 13.2.86, separate headers and runtime libraries for 13.1.1.3 and 13.3.0. Both matched cublasLtGetVersion. The selector source is blob d037d8b1b62cba5e188ecb91c09a88b69aaf30f3, unchanged from C378 through [7cdc8988](https://github.com/sokrypton/colabfold-cuda/blob/7cdc89889caeac1b19fc53ffe869ef84a309b485/af3/src/tricontract.cuh#L406-L500). Run `python3 check.py` to replay the recorded results. To regenerate in a clean temporary environment, use `python3 ../reproduce/extract.py /path/to/C378` in this directory, provide the two cuBLAS installations at the paths in [run.sh](run.sh), then run the script with its working directory set to this directory. The trace wraps each heuristic query and returns before the actual multiplication.
