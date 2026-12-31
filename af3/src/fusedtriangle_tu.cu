// fusedtriangle_tu.cu - compiles fusedtriangle's kernels, alone: an edit in fusedtriangle_kernels.cuh rebuilds this file and the link, not af3.cu.
// One line an instance the launchers (fusedtriangle.cuh, in af3.cu) use. A missing line is a link error that names the kernel.
#ifndef AF3_ONE_UNIT
// (the pair stream's format, the same line as in af3.cu and fp8pair.cu: the units share the pair)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "af3_defaults.cuh"     // (AlphaFold 3's own compile-time defaults, the driver's: LN_VEC_MIN_K)
#include "fusedtriangle_kernels.cuh"
template __global__ void gridInK<128, 512, 16, __nv_bfloat16, 16, 1, 1>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 16, float, 16, 1, 1>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 16, zs::T, 16, 1, 1>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 2, __nv_bfloat16, 64, 1, 1>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 2, float, 64, 1, 1>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 2, zs::T, 64, 1, 1>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 4, __nv_bfloat16, 32, 2, 2>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 4, __nv_bfloat16, 64, 1, 3>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 4, float, 32, 2, 2>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 4, float, 64, 1, 3>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 4, zs::T, 32, 2, 2>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 4, zs::T, 64, 1, 3>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 8, __nv_bfloat16, 64, 1, 2>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 8, float, 64, 1, 2>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInK<128, 512, 8, zs::T, 64, 1, 2>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, unsigned long, bool, __half const*, __half*, int, int, bool, float const*, unsigned char*, unsigned char*, unsigned long, unsigned long);
template __global__ void gridInSK<128, 512, 4, 2, __nv_bfloat16>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, bool, __half const*, __half*, int, int, float const*, bool);
template __global__ void gridInSK<128, 512, 4, 2, float>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, bool, __half const*, __half*, int, int, float const*, bool);
template __global__ void gridInSK<128, 512, 4, 2, zs::T>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, bool, __half const*, __half*, int, int, float const*, bool);
template __global__ void gridInSK<128, 512, 4, 4, __nv_bfloat16>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, bool, __half const*, __half*, int, int, float const*, bool);
template __global__ void gridInSK<128, 512, 4, 4, float>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, bool, __half const*, __half*, int, int, float const*, bool);
template __global__ void gridInSK<128, 512, 4, 4, zs::T>(float const*, float const*, float const*, __half const*, __half*, int, unsigned long, bool, __half const*, __half*, int, int, float const*, bool);
template __global__ void gridOutK<128, 128, 2, __nv_bfloat16, 1, 1>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 2, float, 1, 1>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 2, zs::T, 1, 1>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 4, __nv_bfloat16, 1, 3>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 4, __nv_bfloat16, 4, 2>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 4, float, 1, 3>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 4, float, 4, 2>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 4, zs::T, 1, 3>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 4, zs::T, 4, 2>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 8, __nv_bfloat16, 1, 1>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 8, float, 1, 1>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutK<128, 128, 8, zs::T, 1, 1>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutPK<128, 8, __nv_bfloat16, 1, 2>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutPK<128, 8, float, 1, 2>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutPK<128, 8, zs::T, 1, 2>(__half const*, __half const*, float*, int, unsigned long, unsigned long, bool, float const*);
template __global__ void gridOutSK<128, 4, 2, __nv_bfloat16>(__half const*, __half const*, float*, int, unsigned long, bool, float const*);
template __global__ void gridOutSK<128, 4, 2, float>(__half const*, __half const*, float*, int, unsigned long, bool, float const*);
template __global__ void gridOutSK<128, 4, 2, zs::T>(__half const*, __half const*, float*, int, unsigned long, bool, float const*);
template __global__ void lnHeadsK<128, 16, 8, __nv_bfloat16>(float const*, float const*, float const*, __half const*, float*, unsigned long, __half*, int, int, int, bool, unsigned long, float const*, float const*);
template __global__ void lnHeadsK<128, 16, 8, float>(float const*, float const*, float const*, __half const*, float*, unsigned long, __half*, int, int, int, bool, unsigned long, float const*, float const*);
template __global__ void lnHeadsK<128, 16, 8, zs::T>(float const*, float const*, float const*, __half const*, float*, unsigned long, __half*, int, int, int, bool, unsigned long, float const*, float const*);
template __global__ void triInK<128, 4, __nv_bfloat16, false, __nv_bfloat16>(float const*, float const*, float const*, float const*, __half const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long, float const*);
template __global__ void triInK<128, 4, __nv_bfloat16, false, float>(float const*, float const*, float const*, float const*, __half const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long, float const*);
template __global__ void triInK<128, 4, __nv_bfloat16, false, zs::T>(float const*, float const*, float const*, float const*, __half const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long, float const*);
template __global__ void triInK<128, 8, __nv_bfloat16, false, __nv_bfloat16>(float const*, float const*, float const*, float const*, __half const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long, float const*);
template __global__ void triInK<128, 8, __nv_bfloat16, false, float>(float const*, float const*, float const*, float const*, __half const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long, float const*);
template __global__ void triInK<128, 8, __nv_bfloat16, false, zs::T>(float const*, float const*, float const*, float const*, __half const*, __half const*, __nv_bfloat16*, __nv_bfloat16*, __half*, int, int, unsigned long, float const*);
template __global__ void triOutK<128, 4, __nv_bfloat16, false, __nv_bfloat16>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutK<128, 4, __nv_bfloat16, false, float>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutK<128, 4, __nv_bfloat16, false, zs::T>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutK<128, 8, __nv_bfloat16, false, __nv_bfloat16>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutK<128, 8, __nv_bfloat16, false, float>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutK<128, 8, __nv_bfloat16, false, zs::T>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutPK<128, 4, __nv_bfloat16, false, __nv_bfloat16>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutPK<128, 4, __nv_bfloat16, false, float>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutPK<128, 4, __nv_bfloat16, false, zs::T>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutPK<128, 8, __nv_bfloat16, false, __nv_bfloat16>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutPK<128, 8, __nv_bfloat16, false, float>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutPK<128, 8, __nv_bfloat16, false, zs::T>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutSK<128, 4, 2, __nv_bfloat16, __nv_bfloat16>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutSK<128, 4, 2, __nv_bfloat16, float>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
template __global__ void triOutSK<128, 4, 2, __nv_bfloat16, zs::T>(__nv_bfloat16 const*, float const*, float const*, __half const*, __half const*, float*, int, int, unsigned long, float const*);
#endif
