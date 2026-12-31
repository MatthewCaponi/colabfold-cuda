// tok90_1_tu.cu - compiles tok90_5s2qK, tok90K, tok90_5wgK, tok90_5wg_pv8tK, tok90R400_128ctaB8K, alone
// One line an instance the launchers (in af3.cu) use. A missing line is a link error that names the kernel.
#ifndef AF3_ONE_UNIT
#ifndef AF3_Z_F16
#define AF3_Z_F16 1          // (the pair stream's format, the same line as in af3.cu and fp8pair.cu: the units share the pair)
#endif
#define LF_TOK90_UNIT 1
// THIS unit's overflow words. The kernels raise them by name; the driver reads and clears every unit's (tok90.cuh: tokOvfWords)
#include <cuda_runtime.h>
namespace fl90 { static __device__ unsigned LF_FL_PVOVF = 0u; }
namespace tk90 { static __device__ unsigned TOK_S192_OVF_MASK = 0u; static __device__ int TOK_S192_OVF_MAX = 0; }
#include "tok90_kernels.cuh"
namespace tk90 {
TokWords tokWords1() {
  void *o = nullptr, *a = nullptr, *b = nullptr;
  cudaError_t e = cudaGetSymbolAddress(&o, fl90::LF_FL_PVOVF);
  if (!e) e = cudaGetSymbolAddress(&a, TOK_S192_OVF_MASK);
  if (!e) e = cudaGetSymbolAddress(&b, TOK_S192_OVF_MAX);
  return { (unsigned*)o, (unsigned*)a, (int*)b, e };
}
#if LF_FL90
template __global__ void tok90_5s2qK<false, 16, true, 0, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 16, true, 2, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 16, true, 2, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 16, true, 2, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 16, true, 4, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 16, true, 4, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 16, true, 4, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 16, true, 5, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 16, true, 5, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 16, true, 5, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 0, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 2, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 2, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 2, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 4, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 4, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 4, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 5, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 5, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 32, true, 5, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 0, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 2, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 2, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 2, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 4, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 4, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 4, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 5, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 5, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 48, true, 5, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 0, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 2, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 2, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 2, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 4, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 4, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 4, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 5, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 5, true, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<false, 64, true, 5, true, true>(const __grid_constant__ std::conditional<true, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<true, 16, true, 0, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<true, 16, true, 2, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<true, 32, true, 0, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<true, 32, true, 2, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<true, 48, true, 0, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<true, 48, true, 2, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<true, 64, true, 0, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90_5s2qK<true, 64, true, 2, false, false>(const __grid_constant__ std::conditional<false, tk90::ParamsQg8, tk90::Params>::type p);
template __global__ void tok90K<1, 2, 4, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 2, 4, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 2, 4, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 2, 4, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 2, 4, true, false, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 2, 4, true, false, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 2, 4, true, true, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 2, 4, true, true, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 3, 3, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 3, 3, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 3, 3, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 3, 3, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 3, 3, true, false, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 3, 3, true, false, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 3, 3, true, true, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 3, 3, true, true, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 4, 2, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 4, 2, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 4, 2, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 4, 2, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 4, 2, true, false, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 4, 2, true, false, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 4, 2, true, true, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<1, 4, 2, true, true, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, false, false, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, false, false, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, false, false, true, false>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, false, false, true, true>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, false, true, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, false, true, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, true, false, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, true, false, false, true>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, true, false, true, false>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, true, false, true, true>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, true, true, false, false>(const __grid_constant__ Params p);
template __global__ void tok90K<2, 4, 1, true, true, false, true>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 16, false, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 16, true, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 16, true, 1, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 16, true, 2, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 32, false, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 32, true, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 32, true, 1, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 32, true, 2, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 48, false, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 48, true, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 48, true, 1, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 48, true, 2, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 64, false, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 64, true, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 64, true, 1, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<false, 64, true, 2, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 16, false, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 16, true, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 16, true, 1, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 16, true, 2, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 32, false, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 32, true, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 32, true, 1, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 32, true, 2, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 48, false, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 48, true, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 48, true, 1, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 48, true, 2, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 64, false, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 64, true, 0, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 64, true, 1, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wgK<true, 64, true, 2, false>(const __grid_constant__ Params p);
template __global__ void tok90_5wg_pv8tK<false, 16, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<false, 16, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<false, 32, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<false, 32, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<false, 48, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<false, 48, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<false, 64, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<false, 64, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 16, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 16, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 16, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 32, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 32, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 32, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 48, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 48, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 48, true, true>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 64, false, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 64, true, false>(const __grid_constant__ VtParams p);
template __global__ void tok90_5wg_pv8tK<true, 64, true, true>(const __grid_constant__ VtParams p);
// (not a template: tok90R400_128ctaB8K)
#endif
}
#endif  // AF3_ONE_UNIT
