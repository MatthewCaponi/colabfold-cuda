#!/bin/bash
set -euo pipefail
umask 077
ulimit -c 0
trap 'echo FAILED "$LINENO" >fail' ERR
date -u
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv | tee hw
grep -Eq "H100 80GB HBM3|H100 SXM" hw
nvcc --version
sha256sum -c SHA256SUMS
time timeout 300 nvcc -std=c++17 -O3 -arch=sm_90a --use_fast_math -Xptxas=-v -Xptxas=--split-compile=4 reader.cu -lcuda -o reader >build.log 2>&1
sha256sum reader
date -u
time timeout 60 ./reader 1 0 553 >quick.csv 2>quick.log
echo verified
for seed in 1222 1223; do
  time timeout 180 ./reader 32 12 "$seed" >"$seed.csv" 2>"$seed.log"
  date -u
done
touch done
