"""CPU coverage of the dense RC8 grid split. Requires Git, Python 3 and Clang++.

Run python coverage.py /path/to/unpatched/8a83a13f8 from any directory.
Apply the adjacent rc8.patch to temporary copies. Extract the row launcher,
itemAt and column grid-stride loops, assuming default dense E5 --approx=2
inputs reaching Rc8Fork::split. Check #1817 separately if K2b is selected.
Device arithmetic, barriers and stream execution need GPU tests.
"""
import ctypes as ct
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[2]


def between(s, first, end):
    i = s.index(first)
    return s[i:s.index(end, i)]


def function(s, first):
    return between(s, first, "\n}") + "\n}\n"


def line(s, first):
    return next(x for x in s.splitlines() if x.strip().startswith(first)) + "\n"


PRE = r"""
using uint8_t=unsigned char;
using uint32_t=unsigned;
using uint64_t=unsigned long long;
using size_t=decltype(sizeof(int));
struct alignas(128) CUtensorMap { uint64_t data[16]; };
struct dim3 { unsigned x; explicit dim3(unsigned x): x(x) {} };
namespace std {
template<class T,T v> struct integral_constant { static constexpr T value=v; };
using true_type=integral_constant<bool,true>;
using false_type=integral_constant<bool,false>;
int min(int a,int b){ return a<b ? a:b; }
int max(int a,int b){ return a>b ? a:b; }
template<unsigned N> int max(const int (&v)[N]) {
    int m=v[0]; for(int a:v) m=max(m,a); return m;
}
}
using std::min;
uint32_t __umulhi(uint32_t a,uint32_t b){ return (uint64_t(a)*b)>>32; }
#define LF_TLS
#define FL90_DEVI
#define CK(x) (void)(x)
#define __global__
#define __grid_constant__
#define __launch_bounds__(...)
constexpr const char* getenv(const char*){ return nullptr; }
constexpr int atoi(const char*){ return 0; }
namespace lfmath {
constexpr bool allowApprox(){ return true; }
constexpr bool allowApprox2(){ return true; }
}
constexpr bool SPARSE_PASS=false;
constexpr bool approxExpAllowed(){ return true; }
constexpr bool hopperKernels(){ return true; }
namespace fl90 { constexpr int flFastMax(bool){ return 2048; } }
constexpr bool pdlOn(){ return true; }
constexpr int cudaFuncAttributeMaxDynamicSharedMemorySize=0;
template<class K> int cudaFuncSetAttribute(K,int,int){ return 0; }
void checkPvHaccScale(float,int,bool){}
int V8T_LAUNCHES=0;
int error;
#define CHECK(cond) do { if(!(cond)){ error=__LINE__; return; } } while(0)
#define fprintf(...) (void)0
void lfExit(int){ error=__LINE__; }
#ifdef _WIN32
extern "C" void* memset(void* d,int c,size_t n) {
    for(size_t i=0;i<n;++i) ((volatile unsigned char*)d)[i]=(unsigned char)c;
    return d;
}
extern "C" void* memcpy(void* d,const void* s,size_t n) {
    for(size_t i=0;i<n;++i) ((volatile unsigned char*)d)[i]=((const unsigned char*)s)[i];
    return d;
}
extern "C" int _fltused=0;
#define OUT extern "C" __declspec(dllexport)
#else
#define OUT extern "C"
#endif
"""


def row_source(f, dev, stream):
    # Only the dense two-slot, frozen, E5 kernel should reach itemAt. Keep the
    # template arguments selected by the actual launcher, including SPLIT.
    k = (line(dev, "template <int LAST, bool ROW_HEADS, int EXPF = 16, bool SPLIT = false, bool PV8")
         + stream[stream.index("__global__ void __launch_bounds__(640, 1) streamRows8_4x4K("):])
    return "".join([
        r"""
constexpr int MAX_TILES=1408*22;
uint8_t visits[MAX_TILES];
int expected,selected,calls;
dim3 gridDim(0),blockIdx(0);
template<int BIT,class K>
void trunkPdlLaunchMask(int,K fn,dim3 grid,dim3 block,size_t, const Params& p){
    CHECK(BIT==3 && grid.x==expected && block.x==640 && ++calls==1);
    gridDim=grid;
    fn(p);
}
""",
        k[:k.index("  static_assert(!SPARSE")],
        between(k, "constexpr bool P8T =", "constexpr int EF ="),
        r"""
    CHECK(PV8 && V8T && PV8_E5 && FZ && !SPARSE && !BT && QSL==2);
    CHECK(ROW_HEADS && LAST==16*((p.n-1)%BK/16+1));
    selected=EXPF*10+SPLIT;
    const int n=p.n, heads=p.heads;
""",
        between(k, "const int qt1 = (n + BQ - 1)", "// (Fable dual-warp"),
        between(k, "const int G = (int)gridDim.x;", "auto getItemMask ="),
        r"""
    const int padded=kv8pRows(n);
    CHECK(heads*rg4==padded && padded*qt1<=MAX_TILES);
    for(int i=0;i<padded*qt1;++i) visits[i]=0;
    for(blockIdx.x=0;blockIdx.x<G;++blockIdx.x) {
        int q,row,h; bool pair;
        for(int step=0;itemAt(step,q,row,h,pair);++step) {
            const int rows=P8 && pair ? 8:4;
            const int tiles=P8 && pair ? 2:((isTri(pair,q)||(!P8 && pair)) ? 3:4);
            CHECK(step<p.items && row>=0 && row%rows==0 && row+rows<=padded);
            CHECK(h>=0 && h<heads && q>=0 && q%BQ==0 && q/BQ+tiles<=qt1);
            for(int i=row;i<row+rows;i+=4)
                for(int j=q/BQ;j<q/BQ+tiles;++j)
                    CHECK(++visits[(h*rg4+i/4)*qt1+j]==1);
        }
    }
    for(int i=0;i<padded*qt1;++i) CHECK(visits[i]==1);
}
template<int LAST>
""",
        function(f, "inline void streamRows8_4x4("),
        r"""
void row(const Params& p,int grid,int last) {
    expected=grid; calls=0;
    const int pvHaccMode8=3;
    // Default use4x3 in pvHaccPlan covers the 1400-token serial control.
    const bool useRh8=(p.n>=961 && p.n<=1400) || p.n<=1280;
""",
        between(f, "if (last <= 16) streamRows8_4x4<16>", "if (fork8) fork8->finishRow()"),
        "    if(!error) CHECK(calls==1);\n}\n",
    ])


def column_source(c, g, opt):
    if opt:
        body = between(c, "using LY = LayGC8_Opt;", "using LY = LayGC8;")
        prefetch = line(body, "if (k + 1 < nIter) { const int tn")
    else:
        body = between(c, "using LY = LayGC8;", "// K2a:")
        prefetch = (line(body, "if (issuer && k + 1 < nIter) {") +
                    line(body, "issueP(first +") + "}\n")
    # Enumerate the actual TMA coordinates. K and V share a buffer with four
    # identical head planes. Each box covers four 512-byte chunks per plane.
    stores = re.findall(r"const int z = .*?\n +tma3Store\(&p\.m[kv]8t,.*?;", body)
    if len(stores) != 2:
        raise ValueError("expected K and V store sites")
    return "".join([
        "void column" + str(opt) + "(int n,int stride,int sms){\n",
        "    Col p{}; p.qPk=qPackedOn(n);\n",
        line(g, "const int T = (n + 63) / 64;"),
        line(g, "p.n = n; p.T = T; p.tiles = n * T;"),
        line(body, "using LY ="),
        f"    constexpr bool O={opt};\n",
        line(c, "constexpr int RW = O ? detail::LayGC8_Opt"),
        between(c[c.index("RC8_LINK void launch_ginColOnly90K8"):],
                "const int need =", "static LF_TLS"),
        r"""
    CHECK(grid==sms && RW==LY::RW && p.tiles==n*T && p.tiles<=MAX_TILES);
    gridDim.x=grid;
    for(int i=0;i<p.tiles;++i) visits[i]=0;
    const int slots=8*kv8pRows(n)*T;
    CHECK(slots<=8*MAX_TILES);
    for(int i=0;i<slots;++i) chunks[i]=0;
    for(blockIdx.x=0;blockIdx.x<grid;++blockIdx.x) for(int wg=0;wg<RW;++wg) {
""",
        between(body, "const int stride = (int)gridDim.x", "auto issueP"),
        r"""
      // The producer must prefetch exactly the next consumer's tile and stage.
      int issuedRow=-1, issuedQ=-1, issuedStage=-1;
      constexpr bool issuer=true;
      auto issueP_rc=[&](int r,int q,int s){ issuedRow=r; issuedQ=q; issuedStage=s; };
      auto issueP=[&](int tile,int s){ issueP_rc(tile%p.n,64*(tile/p.n),s); };
""",
        line(body, "if (issuer && nIter > 0)"),
        between(body, "for (int k = 0; k < nIter; ++k)", "uint8_t* sP"),
        r"""
        CHECK(t>=0 && t<p.tiles && ar==t%n && b0==(t/n)*64 && st==(k&1));
        CHECK(issuedRow==ar && issuedQ==b0 && issuedStage==st);
        CHECK(++visits[t]==1);
""",
        prefetch,
        between(body, "if (p.qPk) tma4StoreHint", "asm volatile("),
        *["{\n" + store + "\n}\n" for store in stores],
        r"""
      }
    }
    for(int i=0;i<p.tiles;++i) CHECK(visits[i]==1);
    // A group has 16 K chunks in row order and 16 V chunks in column order.
    // Stores must never touch the padded rows in an incomplete last group.
    for(int i=0;i<slots;++i) {
        int r=4*(i/32/T)+(i%32<16 ? (i%32)/4:i%4);
        CHECK(chunks[i]==(r<n));
    }
}
""",
    ])


def k2_source(c, gout, goutdev):
    # #1817 changes the downstream fused K2b. Neither edge nor nonedge should
    # inherit the K1 column cap. Test their default KDA mode and common tileAt.
    kernel = c[c.index("__global__ void __launch_bounds__(512, 1) goutTrans3TinE8KBoth("):]
    launch = function(c, "RC8_LINK void launch_goutTrans3TinE8KBoth(")
    for edge in ("true", "false"):
        site = f"launch_goutTrans3TinE8KBoth(pt, useI8, {edge}, sms, STREAM, pdl);"
        if gout.count(site) != 1:
            raise ValueError("missing full-grid K2b launch: " + site)
    if ("if constexpr (KDA_OPT)" not in kernel or
            "launchPdl(detail::goutTrans3TinE8KBoth<I, E, false, true>, grid," not in launch):
        raise ValueError("expected #1817 KDA specialization")
    return "".join([
        "namespace k2 {\n", line(c, "constexpr int C ="),
        function(c, "struct LayGT3TinB8 {"), ";\n",
        "struct LayT3 {\n", line(goutdev[goutdev.index("struct LayT3 {"):], "static constexpr int NCWG ="),
        "};\ntemplate<class P>\n", function(c, "void edgeAtRc("),
        function(gout, "inline bool gt3Narrow("), function(gout, "inline bool gtTinEdgeOn("),
        r"""
template<bool EDGE> void check(int n,int sms) {
    using L=LayGT3TinB8;
    static_assert(L::NCWG==LayT3::NCWG);
    const int rem=n%64, rowCount=n, bodyTilesRow=n/64;
    // gtTinEdgeOn defaults to the 17..32-column case only.
    if(EDGE && !gtTinEdgeOn(n)) return;
    const bool e48=false;
""",
        line(gout, "const int er = (rem <= 16 || e48)"),
        line(gout, "const int bodyTiles = rowCount * bodyTilesRow, edgeTiles = e48"),
        r"""
    struct { int n,tiles,pairs,narrow,tilesRow,bodyTiles,er,esub; } p{};
    p.n=n; p.tilesRow=EDGE ? bodyTilesRow : (n+63)/64;
    p.tiles=EDGE ? bodyTiles+edgeTiles : n*p.tilesRow;
    p.bodyTiles=bodyTiles; p.er=er; p.esub=1;
""",
        line(gout, "p.pairs = (p.tiles + LayT3::NCWG"),
        line(gout, "p.narrow = gt3Narrow(p.tiles, sms)"),
        between(launch, "static const int gttOpt =", "constexpr size_t SM ="),
        r"""
    CHECK(grid==sms && mode==(n>=640 ? 2:0) && p.tiles<=MAX_TILES);
    gridDim.x=grid;
    for(int i=0;i<p.tiles;++i) visits[i]=0;
    for(blockIdx.x=0;blockIdx.x<grid;++blockIdx.x) {
""",
        between(kernel, "const int stride = (int)gridDim.x", "if (tid < C)"),
        r"""
        for(int it=0;it<nIter;++it) for(int cw=0;cw<L::NCWG;++cw) {
            bool valid,edge; int ar,b0;
            int t=tileAt(it,cw,valid);
            CHECK(t>=0 && t<p.tiles);
            if(!valid) continue;
            tileOf(t,edge,ar,b0);
            CHECK(ar>=0 && ar<n && b0>=0 && b0<n && b0%64==0);
            CHECK(edge==(EDGE && t>=bodyTiles));
            if(edge) CHECK(ar==2*(t-bodyTiles) && b0==64*bodyTilesRow);
            else CHECK(t==ar*p.tilesRow+b0/64);
            CHECK(++visits[t]==1);
        }
    }
    for(int i=0;i<p.tiles;++i) CHECK(visits[i]==1);
}
}
""",
    ])


def source(root, temp):
    names = ("flash90", "rowcol8_90", "goutggin90", "common", "pairtrack",
             "flash90_dev", "flash90_stream8", "gout90", "gout90_dev")
    src = temp / "af3" / "src"
    src.mkdir(parents=True)
    for name in names:
        filename = name + ".cuh"
        raw = (root / "af3" / "src" / filename).read_bytes()
        (src / filename).write_bytes(raw.replace(b"\r\n", b"\n"))
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=error", "-"],
                   input=(HERE / "rc8.patch").read_bytes().replace(b"\r\n", b"\n"),
                   cwd=temp, check=True, env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(HERE)))
    f, c, g, h, p, dev, stream, gout, goutdev = [
        (src / (name + ".cuh")).read_text(encoding="utf8") for name in names]
    return "".join([
        PRE, line(dev, "constexpr int BQ ="), function(dev, "struct Params {"), ";\n",
        function(h, "inline int trunkPdlEnv()"), function(h, "inline int trunkPdlMask(bool"),
        line(h, "inline bool qPackedPadPass() {"),
        function(h, "inline bool qPackedOn("), function(p, "inline int gridBiasStride("),
        *[line(h, "inline int "+key+"(") for key in ("qHintMode","qOrderMode","biasHintMode","kv8pRows")],
        function(f, "inline int kvFirst("), line(f, "inline int pv8Level("), line(f, "inline bool pv8Env("),
        line(f, "inline int flFzMode()"), function(f, "inline bool flQ8Slots2("),
        between(f, "inline bool flFrozen8(", "#define FL90_DEVI"),
        function(dev, "FL90_DEVI bool split16Item("),
        between(f, "static int split(const Params&", "  int start("),
        row_source(f, dev, stream),
        "namespace detail {\n", between(c, "struct LayGC8 {", "template <bool OPT = false"),
        r"""
}
using namespace detail;
struct Col { int n,T,tiles,stride; bool qPk; int mk8t=0,mv8t=1; };
uint8_t chunks[8*MAX_TILES];
#define tma3Store(dst,sm,x,y,h) do { \
    int pitch=*(dst)==0 ? 1:4; \
    CHECK((h)==0 && (x)%128==0 && (x)/128<pitch && (x)>=0 && (y)>=0); \
    for(int j=0;j<4;++j) { \
        int slot=((y)+j)*pitch+(x)/128; \
        int base=32*((ar/4)*p.T+b0/64); \
        CHECK(slot==base+(pitch==1 ? 4*(ar%4)+j : 16+4*j+(ar%4))); \
        CHECK(slot>=0 && slot<slots && ++chunks[slot]==1); \
    } \
} while(0)
#define tma3StoreHint(dst,sm,x,y,z,pol) CHECK((x)==0 && (y)==b0 && (z)==ar)
#define tma4StoreHint(dst,sm,x,y,z,h,pol) CHECK((x)==0 && (y)==b0 && (z)==ar && (h)==0)
""",
        column_source(c, g, 1), column_source(c, g, 0),
        k2_source(c, gout, goutdev),
        r"""
OUT int verify(int n,int* info) {
    error=0;
    const int sms=132, stride=gridBiasStride(n), last=(n-1)%BK+1;
    if(n>=385) {
        k2::check<false>(n,sms);
        if(error) return error;
        k2::check<true>(n,sms);
        if(error) return error;
    }
    Params p{};
    p.n=p.rows=n; p.heads=4;
    p.use195=p.out8=p.k8t=p.kv8p=p.pv8t=true;
    p.outSc=1.f; p.pv8Th=12.5f; p.kvf=kvFirst(true,true);
    if(qPackedOn(n)){ p.qHp=n; p.qOrd=qOrderMode(); p.qHint=qHintMode(); }
    const int qt1=(n+BQ-1)/BQ, rg4=(p.rows+3)/4, heads=p.heads;
""",
        between(f[f.index("if (use4x4_8) {"):], "const int nTri =", "bool spRan8"),
        r"""
    int c=split(p,sms,lastW8,stride);
    info[0]=c;
    if(!c && n!=1400 && n!=1001) return error;
    if((c && (n%8 || kv8pRows(n)!=n)) || c<0 || c>=sms) return __LINE__;
    row(p,sms,last);
    if(error) return error;
    int baseline=selected;
    if(c) {
        row(p,sms-c,last);
        if(error) return error;
        if(selected!=baseline) return __LINE__;
    }
    info[1]=selected;
    column1(n,stride,c ? c:sms);
    if(error) return error;
    column0(n,stride,c ? c:sms);
    if(error) return error;
    size_t halfBytes, liveBytes;
    const size_t qBytes=size_t(128)*n*n;
""",
        between(f, "halfBytes = 512 * n * n;", "if (kv !="),
        r"""
    size_t need=128*n*n+65536*((n+3)/4)*qt1+8*n*stride;
    if(need!=liveBytes+8*n*stride || need>halfBytes || halfBytes!=512*n*n ||
       ((qBytes|halfBytes|liveBytes)&127)) return __LINE__;
    if(n==1001 && (c || liveBytes!=(qBytes+16384*n*qt1+786432))) return __LINE__;
    info[2]=int(halfBytes-need);
    return 0;
}
""",
    ])


def build(temp, code):
    clang = shutil.which(os.environ.get("CXX", "clang++"))
    if not clang and os.name == "nt":
        root = Path("C:/Program Files/Unity/Hub/Editor")
        clang = next(root.glob("*/Editor/Data/PlaybackEngines/WebGLSupport/BuildTools/Emscripten/llvm/clang++.exe"), None)
    if not clang:
        raise RuntimeError("Set CXX to a C++17 compiler (Clang++ with LLD on Windows)")
    cmd = [clang, "-std=c++17", "-O2", "-fno-threadsafe-statics", "-fno-exceptions",
           "-fno-rtti", "-nostdinc", "-x", "c++"]
    if os.name == "nt":
        subprocess.run(cmd + ["-c", "-", "-o", "check.obj"], cwd=temp, input=code.encode(), check=True)
        subprocess.run([str(Path(clang).with_name("lld.exe")), "-flavor", "link", "/dll",
                        "/noentry", "/nodefaultlib", "/out:check.dll", "check.obj"], cwd=temp, check=True)
        return temp / "check.dll"
    subprocess.run(cmd + ["-shared", "-fPIC", "-Wl,-Bsymbolic", "-", "-o", "check.so"],
                   cwd=temp, input=code.encode(), check=True)
    return temp / "check.so"


def check(lib, code):
    lib.verify.argtypes = [ct.c_int, ct.POINTER(ct.c_int)]
    scored = {200: 0, 400: 47, 600: 40, 800: 34, 1000: 30, 1001: 0, 1200: 26, 1400: 0}
    passed = []
    for n in range(1, 1409):
        info = (ct.c_int * 3)()
        err = lib.verify(n, info)
        if err:
            raise AssertionError((n, err, code.splitlines()[err - 1].strip()))
        col, kernel, spare = info
        if col and (n % 8 or n < 385 or n > 1280):
            raise AssertionError((n, "unexpected split", col))
        if col:
            passed.append((n, spare))
        if n in scored:
            if col != scored[n]:
                raise AssertionError((n, col, scored[n]))
            launch = f"{132-col} row + {col} col" if col else "serial"
            print(f"n={n}: {launch}" + (f", EXPF={kernel//10}, SPLIT={kernel%10}" if kernel else ""))
    if len(passed) != 62:
        raise AssertionError(("unexpected number of eligible lengths", len(passed)))
    print("PASS: serial 1001, 1004 K/V rows (+786,432 bytes), padded stores untouched")
    print("PASS: full-grid K2b if selected, n=385..1408, #1817 at >=640, including default edges")
    print(f"PASS: {len(passed)} eligible lengths, {sum(n*((n+63)//64) for n,_ in passed):,} "
          f"tiles per schedule, minimum spare bytes per half {min(s for _,s in passed):,}")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_ROOT
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        os.environ.update(TEMP=temp, TMP=temp, TMPDIR=temp)
        code = source(root, Path(temp))
        lib = ct.CDLL(str(build(Path(temp), code)))
        try:
            check(lib, code)
        finally:
            if os.name == "nt":
                import _ctypes
                _ctypes.FreeLibrary(lib._handle)
