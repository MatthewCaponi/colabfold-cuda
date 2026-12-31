"""Extract exact dense kernel at 8af2e7368 and duplicate with only V layout changes."""
from pathlib import Path
import hashlib


ROOT = Path(__file__).resolve().parent
SRC = ROOT.parents[2] / "af3" / "src"
BASE = "8af2e7368513ce9e0c5496d3bdd8c9d25542e411"

def get(name, lo, hi):
    return "".join((SRC/name).read_text(encoding="utf8").splitlines(keepends=True)[lo-1:hi])

def write(name,s):
    (ROOT/name).write_bytes(s.encode())

def generate():
    d = "flash90_dev.cuh"
    h = "flash90.cuh"
    s = "flash90_stream8.cuh"

    pre = "// Dense KV8P hardware test, source " + BASE + "\n"
    pre += r"""#pragma once
namespace progressive_row {
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
"""
    common="kern_dev.cuh"
    pre += get(common,186,186)+get(common,184,184)+get(common,203,206)+get(common,193,201)
    pre += get(d,16,22) + get(d,53,59) + get(d,74,121) + get(d,179,847)
    generic = get(d,797,847)
    assert generic.count("v8 + 32u") == 1
    pre += generic.replace("void softmaxPV8(", "void softmaxStrip(").replace("v8 + 32u", "v8 + 256u")
    pre += "#endif\n#ifndef __CUDACC_RTC__\ninline void lfExit(int code) { std::exit(code); }\n"
    pre += get(h,670,765) + "#endif\n" + get(d,1370,1377)
    k = get(s,849,2063).replace('#include "flash90_items8.inc"', (SRC/"flash90_items8.inc").read_text(encoding="utf8"))
    assert k.count("v8d + 2ull") == 1 and k.count("v8 + 32u") == 2 and k.count("softmaxPV8<") == 2
    desc = get(s,1298,1298)
    assert 'v8DescHi =' in desc and k.count(desc) == 1
    custom = k.replace(desc, "  constexpr uint64_t v8DescHi = (8ull << 16) | (128ull << 32);\n")
    custom = custom.replace("v8 + 32u", "v8 + 256u").replace("v8d + 2ull","v8d + 16ull")
    custom = custom.replace(" streamRows8_4x4K(", " stripK(").replace("softmaxPV8<","softmaxStrip<")
    # Negative control: only forget row 3's generic final step in the BS8 quad loop.
    broken = custom.replace(" stripK(", " brokenK(").replace("softmaxStrip<decltype(firstTag)", "softmaxPV8<decltype(firstTag)")
    assert broken.count("softmaxPV8<") == 1
    write("row_src.cuh",pre+k+custom+broken+"""#undef PDL_WAIT
#undef PDL_TRIGGER
#undef LF_FL90
#undef FL90_DEVI
}  // namespace progressive_row
""")
    print("pinned",BASE, "stock body",hashlib.sha256(k.encode()).hexdigest())

def proof():
    # K is left in place. Each c,k refers to a physical packed byte on both sides.
    for pair in [False,True]:
        stage=51200+2048*pair
        for s in range(3):
            addrs=set()
            for x in ([32768+2048,16384] if pair else [32768]):
                base=s*stage+x+8192
                orig=set()
                for c in range(40):
                    for r in range(4):
                        for k in range(64):
                            a=2048*(c//8)+512*r+64*(c%8)+16*((k//16)^((c//2)%4))+k%16
                            b=2048*(c//8)+512*r+128*(k//16)+16*(c%8)+k%16
                            v=(a&~0x1f0)|((((a>>4)^(a>>7))&3)<<7)|((a>>2)&0x70)
                            assert v==b and (b>=8192)==(c>=32)
                            # Descriptor addresses in 16-byte units, for both K32 halves.
                            start=(base+512*r)//16 + 16*(k//32)
                            loc=start + 128*(c//8) + (c%8) + 8*((k//16)%2)
                            assert loc*16+k%16 == base+b and 0 <= loc < 1<<14
                            assert base+b not in addrs and s*stage <= base+b < (s+1)*stage
                            addrs.add(base+b)
                            orig.add(a)
                assert orig==set(range(10240))
            assert len(addrs)==10240*(1+pair)
    print("CPU passed, 92160 addresses in 9 V boxes incl both P8 boxes, second K32 and ones")

if __name__=="__main__":
    proof()
    generate()
    manifest=ROOT/"evidence"/"SHA256SUMS"
    for line in manifest.read_text().splitlines():
        digest, name=line.split()
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError("Source mismatch for "+name)
    write("SHA256SUMS",manifest.read_text())
