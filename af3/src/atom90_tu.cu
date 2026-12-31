// atom90_tu.cu - AF3's unit of the Hopper atom-block kernels (atomffn90ln.cuh + atomffn90t.cuh, with ef2/src/atomffn90.cuh's
// packers and device helpers): a translation unit of its own, as fp8pair.cu is, so that an edit of af3.cu's unit does not
// compile these bodies again and an edit of a body compiles only this file.
// What crosses the boundary (atom90_api.h): the Params structs, the plain pack kernels by declaration, and one selector a
// kernel template - the driver (atom90_host.cuh, in af3.cu's unit) names an instance by the template's own arguments and
// gets its entry, block size and shared memory back, with the instance's attributes set here. The driver launches: the
// stream, the PDL decision (pdlLaunch / pdlNow / packMark), the packing maps and the deferred Qkv / start records never
// leave af3.cu's unit, and the overflow word is the pointer the driver puts in the Params (pvOvf8). No host state here
// beyond one "attributes set" flag an instance.
// Reference: PLUMB's af3/src/atom90_tu.cu on the `faster` branch (2f8f6f89, Batch 52 44dd663d), which showed the cut. The
// difference: there the unit holds the launchers and thread-local copies of the stream and PDL state; here the caller owns both.
// (The lines up to the first include: every AF3 unit's, see af3.cu and fp8pair.cu - zstream.cuh's default is bf16.)
#ifndef AF3_ONE_UNIT          // (-DAF3_ONE_UNIT: af3.cu holds these kernels itself and this file is empty)
#ifndef AF3_Z_F16
#define AF3_Z_F16 1
#endif
#include "af3_defaults.cuh"
#ifndef LF_TLS
#define LF_TLS
#endif
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

// What the bodies use of af3.cu's headers - macros only, token for token (common.cuh: PDL_WAIT / PDL_TRIGGER; ef2/src/triin90.cuh:
// LF_TRI90). Those headers hold plain kernels and host state, so this unit does not include them.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_TRI90 1
#else
#define LF_TRI90 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#else
#define PDL_WAIT() do {} while (0)
#define PDL_TRIGGER() do {} while (0)
#endif

#define AFFN90_KERNELS_ONLY 1   // (ef2/src/atomffn90.cuh: the kernels and their layout, not ESMFold2's host driver)
#include "atom90_kernels.cuh"
#endif  // AF3_ONE_UNIT
