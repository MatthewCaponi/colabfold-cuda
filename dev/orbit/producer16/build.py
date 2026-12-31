"""Extract stock arithmetic at 8af2e7368. No pretrained parameters required."""
from hashlib import sha256
from pathlib import Path
import sys
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3]/"af3/src"
def source(name,digest):
    raw = (root/(name+".cuh")).read_bytes().replace(b"\r",b"")
    assert sha256(raw).hexdigest()==digest, name
    lines = raw.decode().splitlines()
    return lambda i,j:"\n".join(lines[i-1:j])+"\n"
t=source("tout90_kernels","deb9f3e359915553ea14f3f3cd400857ba8f15e8ee28646210b42264a9c135fb")
c=source("rowcol8_90","3210ac95fcbc84da00f7f19f51d96e6e12e84746da9ff31801f71acb5ba6f0cc")
def out(f,body):Path(f).write_bytes(body.encode())
# Generate the two distinct FP32 reduction trees, preserving the source FMA order.
r=t(2105,2111)+t(2114,2146).replace("16 * wiw + 8 * (m & 1) + r8","spos(4*wg+wiw, lane&15)").replace("st + 16384 + (ks >> 2) * 8192","sbase + (ks >> 2) * 32768")+"}\n"
r+=t(2160,2166)+t(2170,2174)+"uint32_t raw8[4][4];\n"
r+=t(203,217).replace("uProd + 64u * ch + 16u * ((uint32_t)wiw ^ ((ch >> 1) & 3u))","uProd + 64u*ch + 16u*wiw").replace("const int m = lane >> 3, r8 = lane & 7;","")
r+=t(2199,2200)+t(2244,2245)+t(2247,2248)+t(2253,2254)+t(2270,2274)+t(2282,2290)+t(2292,2293)
r+=t(2299,2356).replace("16 * wiw + (lane & 15)","spos(4*wg+wiw,lane&15)").replace("st + 16384u + spRow","sbase + spRow").replace("(ks >> 2) * 8192u","(ks >> 2) * 32768u")
r+="""
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncthreads();
if(tid==0) pairStore(o,sbase,I,J);
"""
r+=t(2377,2417).replace("if constexpr (QKV8) {","").replace("uint32_t ax8[4][4];","").replace("const float invA = mxA * (1.f / 127.f), invB =","invA = mxA * (1.f / 127.f); invB =")
assert r.count("{")==r.count("}")
out("math.inc",r)
col=c(851,903).replace("packS8x4(","rowcol8_90::detail::packS8x4(").replace("fenceR4(","rowcol8_90::detail::fenceR4(")
out("col.inc",col)
print("Stock arithmetic hashes verified")
