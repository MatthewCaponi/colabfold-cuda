#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 confirm.py /tmp/g3
nvcc -arch=sm_90a -std=c++17 -O3 pair.cu -lcublasLt -o pair
for option in 'AF3_TC16_LT_RECT=0' 'AF3_TC16_LT_RECT=1 AF3_TC16_LT_OFFGRID=0' 'AF3_TC16_LT_RECT=1 AF3_TC16_LT_OFFGRID=2' 'AF3_TC16_LT_RECT=1 AF3_TC16_LT_TILE=0' 'AF3_TC16_LT_RECT=1 AF3_LT_PLAIN=0'; do
   echo "negative $option"
   env EXPECT_SAME=1 DRY=1 $option ./pair 1 1 1 >guard.csv
done
AF3_TC16_LT_RECT=1 ./pair 40 32 17391 >confirm.csv
echo PASS
