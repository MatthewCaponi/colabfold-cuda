// fusedtransition_tu.cu - compiles fusedtransition's kernels, alone: an edit in fusedtransition_kernels.cuh rebuilds this file and the link, not af3.cu.
// One line an instance the launchers (fusedtransition.cuh, in af3.cu) use. A missing line is a link error that names the kernel.
#ifndef AF3_ONE_UNIT
// (the pair stream's format, the same line as in af3.cu and fp8pair.cu: the units share the pair)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "af3_defaults.cuh"     // (AlphaFold 3's own compile-time defaults, the driver's: LN_VEC_MIN_K)
#include "fusedtransition_kernels.cuh"
template __global__ void fusedTransitionK<128, 4, false, 1, 16, __nv_bfloat16, 1, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, __nv_bfloat16, 2, 3>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, float, 1, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, float, 2, 3>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, zs::T, 1, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 1, 16, zs::T, 2, 3>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 1, 32, __nv_bfloat16, 2, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 1, 32, float, 2, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 1, 32, zs::T, 2, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 2, 16, __nv_bfloat16, 2, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 2, 16, float, 2, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 4, false, 2, 16, zs::T, 2, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 8, false, 1, 32, __nv_bfloat16, 2, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 8, false, 1, 32, float, 2, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<128, 8, false, 1, 32, zs::T, 2, 1>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<64, 4, false, 1, 16, __nv_bfloat16, 2, 3>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<64, 4, false, 1, 16, float, 2, 3>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionK<64, 4, false, 1, 16, zs::T, 2, 3>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionSK<128, 4, 2, __nv_bfloat16, false>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionSK<128, 4, 2, float, false>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionSK<128, 4, 2, zs::T, false>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
template __global__ void fusedTransitionSplitK<256, 4, __nv_bfloat16>(float*, float const*, float const*, __half const*, __half const*, unsigned long, int, float const*, float const*);
#endif
