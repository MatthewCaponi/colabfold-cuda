#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
sha256sum -c source.sha256
nvcc --version
unset AF3_MAP3_L2P
nvcc -O1 -std=c++17 -gencode arch=compute_90a,code=sm_90a \
    --default-stream per-thread --use_fast_math --static-global-template-stub=false \
    -Xptxas=-v e8.cu -o e8 2>&1 | tee build.log
./e8 "$@" 2>&1 | tee run.log
python3 summary.py run.log | tee summary.txt
