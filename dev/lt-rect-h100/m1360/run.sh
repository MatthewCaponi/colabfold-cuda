#!/bin/bash
set -eu
cd /tmp/orbit
export PATH=/usr/local/cuda/bin:$PATH
nvidia-smi --query-gpu=name,power.limit,driver_version --format=csv
nvcc --version | tail -2
echo 'header,runtime,offgrid,C,request,want,got,ordinal,algorithm,tile,custom,splitK,workspace' >plans.csv
for version in 130101 130300; do
   if test "$version" = 130101; then
      p=/tmp/lt1311/nvidia/cu13
   else
      p=/usr/local/cuda/targets/x86_64-linux
   fi
   nvcc -arch=sm_90a -O2 -std=c++17 -I"$p/include" trace.cu -L"$p/lib" -lcublasLt -o trace
   for setting in default 0 2; do
      (export LD_LIBRARY_PATH="$p/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
       unset AF3_TC16_LT_OFFGRID AF3_TC16_LT_TILE AF3_LT_PLAIN
       if test "$setting" != default; then export AF3_TC16_LT_OFFGRID=$setting; fi
       echo "$version $setting"
       AF3_TC16_LT_SAY=1 ./trace >>plans.csv)
   done
done
echo PASS
