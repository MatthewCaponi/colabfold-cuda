// Additional sparse test instantiations, independent of the original two sizes.
#ifndef AF3_ONE_UNIT
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "flash90_stream8.cuh"
namespace fl90 {
#include "orbit8_device.cuh"
}
#if LF_FL90
namespace fl90 {
template __global__ void orbitPlain8K<32, true, 226, false, true, true, false, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitCached8K<32, true, 226, false, true, true, false, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitPlain8K<32, true, 226, false, true, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitCached8K<32, true, 226, false, true, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitPlain8K<32, true, 227, false, true, true, false, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitCached8K<32, true, 227, false, true, true, false, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitPlain8K<32, true, 227, false, true, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitCached8K<32, true, 227, false, true, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitPlain8K<48, true, 228, false, true, true, false, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitCached8K<48, true, 228, false, true, true, false, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitPlain8K<48, true, 228, false, true, true, true, 2, true>(const __grid_constant__ Params p);
template __global__ void orbitCached8K<48, true, 228, false, true, true, true, 2, true>(const __grid_constant__ Params p);
}
#endif
#endif
