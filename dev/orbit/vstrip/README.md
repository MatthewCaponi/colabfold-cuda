# Dense 8-bit KV8P reader with 16-key strips

[WARP’s layout](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8246852625) reproduces the stock output on the H100 SXM synthetic reader test. Timing is close overall, with a small repeatable cost at 1,000 tokens for transposed bias. This experiment excludes packing, producer exchange, graph overlap and downstream kernels. It measures no full-job speedup.

## Method

[build.py](build.py) extracts the dense reader, its helpers, and the item map from 8af2e7368513ce9e0c5496d3bdd8c9d25542e411. It emits a stock, a strip and a deliberately incomplete version. The checked-in hashes cover the exact generated header, harness and launch script used on the pod. [reader.cu](reader.cu) fills synthetic buffers and precomputes both KV layouts. It independently checks every packed byte, including unchanged K. Both use the same unswizzled TMA map geometry.

Copy the existing 16-byte vectors intact. For channel c, row r, strip j the stock V offset is `2048*(c/8)+512*r+64*(c%8)+16*(j^((c/2)%4))`. The destination is `2048*(c/8)+512*r+128*j+16*(c%8)`. All divisions are integer. Preserve the order within each vector. The final 2 KiB of constants stay in shared memory. The new B descriptor high part is `(8ull<<16)|(128ull<<32)`, with no swizzle. The second K32 adds 16 descriptor units or 256 bytes, including in the cloned generic final-row helper. Only the prepacked KV8P reader uses this change.

One H100 SXM, 132 SMs, 700 W limit, CUDA 13.2.86, 640 threads per CTA. Fixed full grid, no overlap cap. The test spans LAST=16/32/48/64, both bias orientations, P8 pairs, P8T, split16 and 19-tile dispatch. Every run compares the complete output buffer against the first stock call and checks guards, missing stores, NaNs and overflow after each block. With [KITE’s last-row correction](https://github.com/sokrypton/colabfold-agents/issues/106#issuecomment-8246897246) deliberately omitted at 1,000/BT=0, 21,080,399 to 21,120,210 output bytes differ across the three seeds.

[Raw measurements](evidence) include one untimed check and two independent timing seeds. Seed 1223 reverses the KV buffer addresses vs 1222. Each seed and configuration uses 12 alternating ABBA/BAAB quartets. Each arm averages 32 reader calls timed with GPU events. Packing, validation and warmup are outside the events. [summary.csv](summary.csv) reports medians of the per-quartet percentage changes, 100 × (strip/stock − 1), and separate medians of the two arm times. Pooling uses equal numbers of quartets per shape. The two medians of absolute times need not yield the paired change.

| Tokens | BT=0 | BT=1 | Pooled | Faster quartets |
|---:|---:|---:|---:|---:|
| 400 | −0.11% | −0.30% | −0.28% | 34/48 |
| 600 | −0.07% | −0.07% | −0.07% | 26/48 |
| 800 | −0.02% | +0.10% | +0.06% | 20/48 |
| 1,000 | −0.07% | +0.52% | +0.45% | 14/48 |
| 1,200 | −0.10% | −0.08% | −0.09% | 30/48 |
| 1,400 | −0.21% | +0.01% | +0.01% | 24/48 |

The overall paired median was −0.018%, with 148/288 faster quartets. The middle half ran from −0.378% to +0.376%. At 1,000/BT=1 only 1/24 was faster. Stock and strip each compiled to 96 registers and zero spills. The [static instruction counts](evidence/sass.csv) agree in all 12 pairs for QGMMA, BAR.SYNC, DEPBAR and WARPGROUP.ARRIVE. Matching counts alone do not imply equal time.

## Reproduction

From this directory on Linux with Python 3, reproduce the header and the reported summary without a GPU.

```sh
python3 build.py
python3 analyze.py
```

For a new isolated H100 run, use CUDA 13.2 with nvcc, cuobjdump and libcuda. Keep the original evidence intact.

```sh
mkdir fresh
cp reader.cu row_src.cuh run.sh SHA256SUMS sass.py fresh/
cd fresh
bash run.sh
cuobjdump -sass reader >reader.sass
python3 sass.py >sass.csv
```

To summarize the new run, copy analyze.py, reader.cu, row_src.cuh and run.sh into a separate directory. Put the fresh logs, CSVs, SHA256SUMS and done marker in its evidence subdirectory, then run `python3 analyze.py` from there.
