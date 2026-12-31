// tok90_2_tu.cu - compiles tok90_2x2K, tok90_7wg600K, tok90_7wg600_pv8tK, tok90_5s3qK, tok90R4OneWaveK, tok90R4_128E8K, tok90R3_pv8tK, alone
// One line an instance the launchers (in af3.cu) use. A missing line is a link error that names the kernel.
#ifndef AF3_ONE_UNIT
#ifndef AF3_Z_F16
#define AF3_Z_F16 1          // (the pair stream's format, the same line as in af3.cu and fp8pair.cu: the units share the pair)
#endif
#define LF_TOK90_UNIT 2
// THIS unit's overflow words. The kernels raise them by name; the driver reads and clears every unit's (tok90.cuh: tokOvfWords)
#include <cuda_runtime.h>
namespace fl90 { static __device__ unsigned LF_FL_PVOVF = 0u; }
namespace tk90 { static __device__ unsigned TOK_S192_OVF_MASK = 0u; static __device__ int TOK_S192_OVF_MAX = 0; }
#include "tok90_kernels.cuh"
namespace tk90 {
TokWords tokWords2() {
  void *o = nullptr, *a = nullptr, *b = nullptr;
  cudaError_t e = cudaGetSymbolAddress(&o, fl90::LF_FL_PVOVF);
  if (!e) e = cudaGetSymbolAddress(&a, TOK_S192_OVF_MASK);
  if (!e) e = cudaGetSymbolAddress(&b, TOK_S192_OVF_MAX);
  return { (unsigned*)o, (unsigned*)a, (int*)b, e };
}
#if LF_FL90
template __global__ void tok90_2x2K<false, 16, true, true, false, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 16, true, true, true, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 16, true, true, true, true, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 16, true, true, true, true, true, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 16, true, true, true, true, true, 1>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 16, true, true, true, true, true, 2>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 32, true, true, false, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 32, true, true, true, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 32, true, true, true, true, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 32, true, true, true, true, true, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 32, true, true, true, true, true, 1>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 32, true, true, true, true, true, 2>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 48, true, true, false, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 48, true, true, true, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 48, true, true, true, true, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 48, true, true, true, true, true, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 48, true, true, true, true, true, 1>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 48, true, true, true, true, true, 2>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 64, true, true, false, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 64, true, true, true, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 64, true, true, true, true, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 64, true, true, true, true, true, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 64, true, true, true, true, true, 1>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<false, 64, true, true, true, true, true, 2>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 16, true, true, false, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 16, true, true, true, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 16, true, true, true, true, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 16, true, true, true, true, true, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 16, true, true, true, true, true, 1>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 16, true, true, true, true, true, 2>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 32, true, true, false, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 32, true, true, true, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 32, true, true, true, true, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 32, true, true, true, true, true, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 32, true, true, true, true, true, 1>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 32, true, true, true, true, true, 2>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 48, true, true, false, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 48, true, true, true, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 48, true, true, true, true, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 48, true, true, true, true, true, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 48, true, true, true, true, true, 1>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 48, true, true, true, true, true, 2>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 64, true, true, false, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 64, true, true, true, false, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 64, true, true, true, true, false, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 64, true, true, true, true, true, 0>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 64, true, true, true, true, true, 1>(const __grid_constant__ Params p);
template __global__ void tok90_2x2K<true, 64, true, true, true, true, true, 2>(const __grid_constant__ Params p);
template __global__ void tok90_7wg600K<false, 16, false, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 16, true, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 16, true, 1, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 16, true, 2, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 16, true, 2, true, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 32, false, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 32, true, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 32, true, 1, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 32, true, 2, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 32, true, 2, true, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 48, false, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 48, true, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 48, true, 1, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 48, true, 2, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 48, true, 2, true, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 64, false, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 64, true, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 64, true, 1, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 64, true, 2, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<false, 64, true, 2, true, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 16, false, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 16, true, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 16, true, 1, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 16, true, 2, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 32, false, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 32, true, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 32, true, 1, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 32, true, 2, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 48, false, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 48, true, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 48, true, 1, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 48, true, 2, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 64, false, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 64, true, 0, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 64, true, 1, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600K<true, 64, true, 2, true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90_7wg600_pv8tK<false, 16, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<false, 32, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<false, 48, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<false, 64, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 116, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 116, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 116, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 116, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 132, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 132, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 132, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 132, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 148, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 148, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 148, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 148, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 16, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 16, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 164, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 164, true, false, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 164, true, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 164, true, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 32, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 32, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 48, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 48, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 64, false, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_7wg600_pv8tK<true, 64, true, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5s3qK<false, 16, true, 2, false, false>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 16, true, 2, true, false>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 16, true, 2, true, true>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 32, true, 2, false, false>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 32, true, 2, true, false>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 32, true, 2, true, true>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 48, true, 2, false, false>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 48, true, 2, true, false>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 48, true, 2, true, true>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 64, true, 2, false, false>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 64, true, 2, true, false>(const __grid_constant__ Params p);
template __global__ void tok90_5s3qK<false, 64, true, 2, true, true>(const __grid_constant__ Params p);
template __global__ void tok90R4OneWaveK<false, 0>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4OneWaveK<false, 1>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4OneWaveK<false, 2>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4OneWaveK<true, 0>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4OneWaveK<true, 1>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4OneWaveK<true, 2>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128E8K<false, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128E8K<false, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128E8K<true, false>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R4_128E8K<true, true>(const __grid_constant__ R2TailParams p);
template __global__ void tok90R3_pv8tK<false>(const __grid_constant__ R3VtParams p);
template __global__ void tok90R3_pv8tK<true>(const __grid_constant__ R3VtParams p);
#endif
}
#endif  // AF3_ONE_UNIT
