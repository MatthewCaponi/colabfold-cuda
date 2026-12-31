// triingemm_tu.cu - compiles triingemm's kernels, alone: an edit in triingemm_kernels.cuh rebuilds this file and the link, not af3.cu.
// One line an instance the launchers (triingemm.cuh, in af3.cu) use. A missing line is a link error that names the kernel.
#ifndef AF3_ONE_UNIT
// (the pair stream's format, the same line as in af3.cu and fp8pair.cu: the units share the pair)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "af3_defaults.cuh"     // (AlphaFold 3's own compile-time defaults, the driver's: LN_VEC_MIN_K)
#include "triingemm_kernels.cuh"
template __global__ void lnPlaneK<128, __nv_bfloat16, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<128, __nv_bfloat16, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<128, float, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<128, float, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<128, zs::T, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<128, zs::T, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<256, __nv_bfloat16, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<256, __nv_bfloat16, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<256, float, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<256, float, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<256, zs::T, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<256, zs::T, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<320, __nv_bfloat16, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<320, __nv_bfloat16, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<320, float, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<320, float, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<320, zs::T, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<320, zs::T, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, __nv_bfloat16, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, __nv_bfloat16, false, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, __nv_bfloat16, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, __nv_bfloat16, true, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, float, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, float, false, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, float, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, float, true, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, zs::T, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, zs::T, false, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, zs::T, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<384, zs::T, true, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<448, __nv_bfloat16, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<448, __nv_bfloat16, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<448, float, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<448, float, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<448, zs::T, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<448, zs::T, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, __nv_bfloat16, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, __nv_bfloat16, false, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, __nv_bfloat16, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, __nv_bfloat16, true, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, float, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, float, false, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, float, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, float, true, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, zs::T, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, zs::T, false, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, zs::T, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<512, zs::T, true, true>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<64, __nv_bfloat16, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<64, __nv_bfloat16, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<64, float, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<64, float, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<64, zs::T, false, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void lnPlaneK<64, zs::T, true, false>(float const*, __half*, int, int, float const*, float const*);
template __global__ void triInGemmK<128, __nv_bfloat16, false>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<128, __nv_bfloat16, true>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<128, __nv_fp8_e4m3, false>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<128, __nv_fp8_e4m3, true>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<256, __nv_bfloat16, false>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<256, __nv_bfloat16, true>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<256, __nv_fp8_e4m3, false>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<256, __nv_fp8_e4m3, true>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<320, __nv_bfloat16, false>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<320, __nv_bfloat16, true>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<320, __nv_fp8_e4m3, false>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<320, __nv_fp8_e4m3, true>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<384, __nv_bfloat16, false>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<384, __nv_bfloat16, true>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<384, __nv_fp8_e4m3, false>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<384, __nv_fp8_e4m3, true>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<448, __nv_bfloat16, false>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<448, __nv_bfloat16, true>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<448, __nv_fp8_e4m3, false>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<448, __nv_fp8_e4m3, true>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<512, __nv_bfloat16, false>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<512, __nv_bfloat16, true>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<512, __nv_fp8_e4m3, false>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<512, __nv_fp8_e4m3, true>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<64, __nv_bfloat16, false>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<64, __nv_bfloat16, true>(__half const*, float const*, float const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<64, __nv_fp8_e4m3, false>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
template __global__ void triInGemmK<64, __nv_fp8_e4m3, true>(__half const*, float const*, float const*, __half const*, __nv_fp8_e4m3*, __nv_fp8_e4m3*, __half*, int, int, unsigned long);
#endif
