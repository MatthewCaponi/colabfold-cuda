"""Build only the three device kernels and a synthetic input generator from C388."""
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "af3/src"


def lines(file, start, end):
    return "\n".join((SRC / file).read_text(encoding="utf-8").splitlines()[start-1:end]) + "\n"


def source():
    # The slices avoid all host code. Keep the C388 work and memory accesses.
    helpers = lines("kern_dev.cuh", 177, 178)
    for a, b in ((33, 49), (91, 98), (135, 144), (186, 203)):
        helpers += lines("flash_dev.cuh", a, b)
    op = lines("gopmin.cuh", 804, 961)
    assert op.startswith("template <bool DUAL = false>") and "inK8TiledTrans(" in op
    op = op.replace("template <bool DUAL = false>", 'constexpr bool DUAL = true;\nextern "C"')
    vg = lines("msaatt8.cuh", 15, 144)
    assert "vgToHeadsK(" in vg
    joint = (SRC / "gopmin_vg.cuh").read_text(encoding="utf-8").replace("#pragma once", "")
    assert "dualVG(" in joint
    return ("""
#include <cuda_fp16.h>
#include <cuda_fp8.h>
using uint8_t = unsigned char;
using uint32_t = unsigned int;
""" + helpers + "\nnamespace gopm {\nconstexpr int R = 64;\n" +
            lines("gopmin.cuh", 568, 574) + op + "\n}\n" +
            "\nnamespace msa8 {\nconstexpr int R=64, C=64, LDA=144, LDB=144;\n" +
            vg.replace("__global__", 'extern "C" __global__') + "\n}\n" +
            joint.replace("__global__", 'extern "C" __global__') + FILL)


FILL = """
extern "C" __global__ void testFill(void* p,int n,int ty,unsigned seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    unsigned a=(unsigned)i + 747796405u*seed;
    a^=a>>16; a*=0x7feb352du; a^=a>>15; a*=0x846ca68bu; a^=a>>16;
    float x=float(int(a&65535u)-32768)/32768.f;
    if (ty==1) ((half*)p)[i]=__float2half_rn(x*0.2f);
    else ((float*)p)[i]=ty==2 ? float(a>>31) : x;
}
"""


def build():
    cuda = Path(os.getenv("CUDA_HOME", "/usr/local/cuda"))
    nv = ct.CDLL(os.getenv("NVRTC_LIB", "libnvrtc.so"))
    flags = ["--gpu-architecture=sm_90a", "--std=c++17", "--use_fast_math", "-Xptxas=-v",
             "-I" + str(cuda / "include"), "-I" + str(cuda / "include/cccl")]
    args = (ct.c_char_p * len(flags))(*(flag.encode() for flag in flags))
    prog = ct.c_void_p()

    def check(rc):
        if rc:
            raise RuntimeError("NVRTC", rc)

    def read(field):
        size = ct.c_size_t()
        check(getattr(nv, "nvrtcGet" + field + "Size")(prog, ct.byref(size)))
        buf = ct.create_string_buffer(size.value)
        check(getattr(nv, "nvrtcGet" + field)(prog, buf))
        return buf.raw

    check(nv.nvrtcCreateProgram(ct.byref(prog), source().encode(), b"matrix.cu", 0, None, None))
    try:
        rc = nv.nvrtcCompileProgram(prog, len(flags), args)
        print(read("ProgramLog").rstrip(b"\0").decode(errors="replace"))
        check(rc)
        code = read("CUBIN")
        print("cubin", sha256(code).hexdigest())
        return code
    finally:
        nv.nvrtcDestroyProgram(ct.byref(prog))


if __name__ == "__main__":
    build()
