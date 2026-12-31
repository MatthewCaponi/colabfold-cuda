// goutggin90_tu.cu - compiles goutggin90's kernels, alone
// One line an instance the launchers (in af3.cu) use. A missing line is a link error that names the kernel.
#ifndef AF3_ONE_UNIT
// (the pair stream's format, the same line as in af3.cu and fp8pair.cu: the units share the pair)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "kern_dev.cuh"
#include "trans90_dev.cuh"
#include "flash_tc5_dev.cuh"
#include "gout90_dev.cuh"
namespace gout90 {
#include "goutggin90_kernels.cuh"
}
#if LF_GIN90
namespace gout90 {
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, false, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, false, 2, false, false, true, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, false, false, false, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, false, false, true, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, false, false, true, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, false, true, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, false, true, false, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, false, true, true, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, false, true, true, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, true, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, true, false, false, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, true, false, true, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, true, false, true, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, true, true, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, true, true, false, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, true, true, true, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 2, true, true, true, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 3, true, true, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 3, true, true, false, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 3, true, true, true, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGG, true, true, false, false, true, 3, true, true, true, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, false, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, false, false, true, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, false, false, true, 2, false, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, false, false, true, 2, true, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, false, false, true, 2, true, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, false, false, true, 3, false, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, false, false, true, 3, true, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, true, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, true, false, true, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, true, false, true, 2, false, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, true, false, true, 2, true, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<false, false, gout90::ParamsGGE, true, true, true, false, true, 2, true, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, false, gout90::ParamsGG, false, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, false, gout90::ParamsGGE, false, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, false, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, true, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, true, false, true, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, true, false, true, true, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, true, false, true, true, 2, false, true, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, true, false, true, true, 2, true, true, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, true, false, true, true, 3, false, false, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, true, false, true, true, 3, false, true, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, true, false, true, true, 3, true, true, false, false, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGG, true, true, false, true, true, 3, true, true, false, true, 0>(const __grid_constant__ ParamsGG p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, false, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, false, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, false, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, false, true, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, false, true, true, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, false, true, true, 2, false, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, false, true, true, 2, true, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, false, true, true, 3, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, false, true, true, 3, false, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, false, true, true, 3, false, true, false, false, 1>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, true, false, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, true, true, false, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, true, true, true, 2, false, false, false, false, 0>(const __grid_constant__ ParamsGGE p);
template __global__ void goutgGin90K<true, true, gout90::ParamsGGE, true, true, true, true, true, 2, false, true, false, false, 0>(const __grid_constant__ ParamsGGE p);
}
#endif
#endif  // AF3_ONE_UNIT
