#!/bin/bash
set -eu
cd /tmp/orbit
python3 -B confirm.py /tmp/src
grep -F '!ltBenchWidth(np)' pair.cu
sha256sum select.inc confirm.py probe.cu pair.cu /tmp/src/af3/src/tricontract.cuh
i=0
nvcc -arch=sm_90a -std=c++17 -O3 pair.cu -lcublasLt -o pair
for option in 'AF3_TC16_LT_RECT=0' 'AF3_TC16_LT_RECT=1 AF3_TC16_LT_OFFGRID=0' 'AF3_TC16_LT_RECT=1 AF3_TC16_LT_OFFGRID=2' 'AF3_TC16_LT_RECT=1 AF3_TC16_LT_TILE=0' 'AF3_TC16_LT_RECT=1 AF3_LT_PLAIN=0'; do
   echo "negative $option"
   i=$((i+1))
   env EXPECT_SAME=1 DRY=1 $option ./pair 1 1 1 >guard$i.csv
   test "$(wc -l <guard$i.csv)" -eq 52
done
env -u AF3_TC16_LT_RECT EXPECT_SAME=1 DRY=1 ./pair 1 1 1 >guard0.csv
cmp guard0.csv guard1.csv
AF3_TC16_LT_RECT=1 ./pair 40 32 37911 >confirm.csv
echo PASS
