// ORBIT: prepacked V comparison for Hopper. Synthetic inputs only, both biases.
// nvcc -std=c++17 -arch=sm_90a --use_fast_math -O3 reader.cu -lcuda -o reader
#include <vector>
#include <cstring>
#include <cerrno>
#include <climits>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "row_src.cuh"


namespace {
using namespace progressive_row;
using U = cuuint64_t;
constexpr int guard = 256;
constexpr int ordinary = 3*51200 + 2048 + 2*32768 + 10*8 ;
constexpr int paired = ordinary + 3*2048;
constexpr int G=132;
using Words = std::vector<unsigned>;
struct Row {
    Params base{};
    uint8_t *q{}, *kv{}, *storage{}, *out{}, *ref{};
    half *bias{};
    unsigned *ovf{}, *errors{};
    int bytes{};
    uint8_t *alt{};
    CUtensorMap altMap{};
    cudaStream_t stream{};
} row;

void require(bool ok, const char *reason) {
    if (!ok) {
        std::fprintf(stderr, "row probe failed: %s\n", reason);
        std::abort();
    }
}
#define ROW_CK(expr) do { cudaError_t err = (expr); if (err != cudaSuccess) { \
    std::fprintf(stderr,"row %d: %s: %s\n",__LINE__,#expr,cudaGetErrorString(err)); \
    std::abort(); }} while (0)

CUtensorMap make_map(CUtensorMapDataType type, void *ptr, std::array<U,3> dims,
                     std::array<U,2> stride, std::array<cuuint32_t,3> box,
                     CUtensorMapSwizzle sw, bool promote = true) {
    CUtensorMap tm{};
    const cuuint32_t step[3] = {1,1,1};
    auto rc = cuTensorMapEncodeTiled(&tm, type, 3, ptr, dims.data(), stride.data(),
            box.data(), step, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
            promote ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    require(rc == CUDA_SUCCESS, "TMA encoding");
    return tm;
}
} // namespace

// BEGIN DEVICE FIXTURES
namespace progressive_row {
__device__ unsigned row_mix(unsigned x) {
    x ^= x >> 16; x *= 0x85ebca6bu;
    x ^= x >> 13; x *= 0xc2b2ae35u;
    return x ^ (x >> 16);
}
__global__ void random_inputs(uint8_t *q, int nq, uint8_t *kv, int nkv,
                              half *b, int nb, int n, int stride, unsigned seed, bool bt) {
    // Fill the physical packed layouts directly. Each 16 KiB KV8P tile contains
    // 8 KiB K then 8 KiB V. No shape or contents come from a biological sample.
    for (int i = int(blockIdx.x*blockDim.x + threadIdx.x); i < nkv; i += int(gridDim.x*blockDim.x)) {
        unsigned x = row_mix(i ^ seed);
        if (i < nq) q[i] = (x & 0x80u) | (8u + (x & 15u));
        unsigned y = row_mix(x ^ 0x72f3a1edu);
        if (!(i & 8192)) kv[i] = (y & 0x80u) | (0x30u + (y & 31u));
        else kv[i] = 0x24 + int(y % 11u) - 5; // E4M3 (3 + noise)/16
        if (i < nb) {
            // Transpose the live square in physical storage for the BT variant.
            const int u=i%stride, v=(i/stride)%n;
            const int at=bt && u<n ? i+(u-v)*(stride-1) : i;
            b[at] = __float2half(u < n ? (int(x >> 16) - 32768) / 16384.f : 0.f);
        }
    }
}
// Both signs of E4M3 NaN are invalid. Pre-fill output with a NaN to detect missing stores.
__global__ void check_bytes(const uint8_t *out, const uint8_t *ref, int bytes, unsigned *stats) {
    unsigned bad=0, diff=0, nonzero=0;
    for(int i=blockIdx.x*blockDim.x + threadIdx.x; i<bytes; i+=gridDim.x*blockDim.x) {
        unsigned v=out[i];
        bad+=(v&127u)==127u;
        diff+=v!=ref[i];
        nonzero+=(v&127u)!=0u;
    }
    if(bad) atomicAdd(stats,bad);
    if(diff) atomicAdd(stats+1,diff);
    if(nonzero) atomicAdd(stats+2,nonzero);
}

__global__ void permuteV(const uint8_t *src, uint8_t *dst, int bytes) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<bytes;i+=gridDim.x*blockDim.x) {
        int j=(i & 8192) ? ((i & ~0x1f0) | ((((i>>4)^(i>>7))&3)<<7) | ((i>>2)&0x70)) : i;
        dst[j]=src[i];
    }
}
__global__ void checkV(const uint8_t *src,const uint8_t *dst,int bytes,unsigned *errors) {
    unsigned wrong=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<bytes;i+=gridDim.x*blockDim.x) {
        const int base=i&~8191, off=i&8191, cc=(off/2048)*8+((off/16)%8), rr=(off/512)%4, kk=((off/128)%4)*16+off%16;
        int orig=(i&8192) ? base+2048*(cc/8)+512*rr+64*(cc%8)+16*((kk/16)^((cc/2)%4))+kk%16 : i;
        wrong += dst[i]!=src[orig];
    }
    if (wrong) atomicAdd(errors,wrong);
}
} // progressive_row
// END DEVICE FIXTURES


namespace {
enum Test {Stock,Strip,Broken};
const char* names[]={"stock","strip","broken"};
void init(int n, unsigned seed, bool bt) {
    const U N = n, T = (n + 63)/64, S = 64*T;
    const U RT = (N / 4)*T;
    row.bytes = int(N*N*128);
    ROW_CK(cudaMalloc(&row.storage, row.bytes + 2*guard));
    row.out = row.storage + guard;
    ROW_CK(cudaMalloc(&row.ref, row.bytes));
    ROW_CK(cudaMalloc(&row.q, row.bytes));
    ROW_CK(cudaMalloc(&row.kv, 65536*RT));
    ROW_CK(cudaMalloc(&row.alt,65536*RT));
    if(seed&1u) std::swap(row.kv,row.alt);
    ROW_CK(cudaMalloc(&row.bias, 8*N*S));
    ROW_CK(cudaMalloc(&row.ovf, sizeof(unsigned)));
    ROW_CK(cudaMalloc(&row.errors, 3*sizeof(unsigned)));
    ROW_CK(cudaMemset(row.storage, 0xad, row.bytes + 2*guard));
    ROW_CK(cudaMemset(row.out, 0x7f, row.bytes));
    ROW_CK(cudaMemset(row.ovf, 0, sizeof(unsigned)));
    random_inputs<<<1024,256>>>(row.q, row.bytes, row.kv, int(65536*RT), row.bias,
                                 int(4*N*S), n, int(S), seed^0xf35c638du,bt);
    ROW_CK(cudaGetLastError());
    permuteV<<<1024,256>>>(row.kv,row.alt,int(65536*RT));
    ROW_CK(cudaGetLastError());
    ROW_CK(cudaMemset(row.errors,0,4));
    checkV<<<1024,256>>>(row.kv,row.alt,int(65536*RT),row.errors);
    unsigned bad;
    ROW_CK(cudaMemcpy(&bad,row.errors,4,cudaMemcpyDeviceToHost));
    require(!bad,"packing mismatch");
    auto &p = row.base;
    p.qBias=nullptr;
    row.altMap = make_map(CU_TENSOR_MAP_DATA_TYPE_UINT8, row.alt, {128,128*RT,4},
                       {128,16384*RT}, {128,128,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.n = p.rows = n; p.heads = 4; p.out = row.out;
    p.outRowStride = N*128; p.outPosStride = 128;
    p.outSc = 1.f; p.vsub = (n >= 577 ? 3.f : 0.f);
    p.biasT = bt;
    p.noGate = p.use195 = p.k8t = p.kv8p = p.pv8t = p.out8 = true;
    p.pv8Th = 12.5f; p.kvf = 1; p.pvOvf = row.ovf;
    p.mb = make_map(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, row.bias, {S,N,4}, {2*S,2*S*N},
                    {64,64,1}, CU_TENSOR_MAP_SWIZZLE_128B, n <= 1024);
    p.mk8t = make_map(CU_TENSOR_MAP_DATA_TYPE_UINT8, row.kv, {128,128*RT,4},
                       {128,16384*RT}, {128,128,1}, CU_TENSOR_MAP_SWIZZLE_NONE);
    if (n >= 1000) {
        p.qHp = n; p.qOrd = p.qHint = 1;
        p.mq8 = make_map(CU_TENSOR_MAP_DATA_TYPE_UINT8, row.q, {32,N,4*N},
                          {32,N*32}, {32,64,4}, CU_TENSOR_MAP_SWIZZLE_32B);
    } else {
        p.mq8 = make_map(CU_TENSOR_MAP_DATA_TYPE_UINT8, row.q, {128,N,N},
                          {128,N*128}, {32,64,4}, CU_TENSOR_MAP_SWIZZLE_32B);
    }

    constexpr int sms=G;
    const int tiles=(n+63)/64, triples=(4-tiles%4)%4, quads=(tiles-3*triples)/4;
    p.items=n*(quads+triples);
    if(n==1000) {
        require(fillSplit16(p,sms,tiles),"expected split16");
        fillItemDiv(p,sms,4,0,0,n/4,1);
    } else if(n==1200 || n==400) {
        fillTailBal(p,sms,3,quads+triples,quads);
        fillItemDiv(p,sms,quads+triples,quads,triples,n/4,quads+triples);
    } else {
        const int per=2*(tiles/4)+1;
        p.items=4*(n/8)*per;
        if(n==800) {p.tailP=14; p.tailHA=76; p.tailHB=28;}
        fillItemDiv(p,sms,per,0,0,n/8,per,n==800);
    }
    ROW_CK(cudaStreamCreateWithFlags(&row.stream,cudaStreamNonBlocking));
    ROW_CK(cudaDeviceSynchronize());
}

template<int L,int E,bool Split,bool BT,int SM>
void run(Test v, Params& p, bool setup) {
    #define DEVICE_CASE(K) do { \
        if(setup) { \
            ROW_CK(cudaFuncSetAttribute(K<L,true,E,Split,true,true,BT,2,true>, \
                       cudaFuncAttributeMaxDynamicSharedMemorySize,SM)); \
        } else { \
            K<L,true,E,Split,true,true,BT,2,true><<<G,640,SM,row.stream>>>(p); \
        } \
    } while(0)
    if(v==Stock) DEVICE_CASE(streamRows8_4x4K);
    else if(v==Strip) DEVICE_CASE(stripK);
    else if constexpr(Split && !BT) { DEVICE_CASE(brokenK); }
    else require(false,"wrong control");
    #undef DEVICE_CASE
}

template<bool BT>
void dispatch(Test v, bool setup=false) {
    Params p=row.base;
    if(v!=Stock) p.mk8t=row.altMap;
    switch(p.n) {
      case 400: return run<16,124,false,BT,ordinary>(v,p,setup);
      case 1000: return run<48,124,true,BT,ordinary>(v,p,setup);
      case 1400: return run<64,126,false,BT,paired>(v,p,setup);

      case 600: return run<32,126,false,BT,paired>(v,p,setup);
      case 800: return run<32,127,false,BT,paired>(v,p,setup);
      case 1200: return run<48,128,false,BT,ordinary>(v,p,setup);
      default: require(false,"shape not compiled");
    }
}

void validate(Test v, bool save, bool log) {
    if(save) ROW_CK(cudaMemcpy(row.ref,row.out,row.bytes,cudaMemcpyDeviceToDevice));
    unsigned stats[3], ovf;
    ROW_CK(cudaMemset(row.errors,0,sizeof(stats)));
    check_bytes<<<1024,256>>>(row.out,row.ref,row.bytes,row.errors);
    ROW_CK(cudaGetLastError());
    ROW_CK(cudaMemcpy(stats,row.errors,sizeof(stats),cudaMemcpyDeviceToHost));
    ROW_CK(cudaMemcpy(&ovf,row.ovf,sizeof(ovf),cudaMemcpyDeviceToHost));
    uint8_t guards[2*guard];
    ROW_CK(cudaMemcpy(guards,row.storage,guard,cudaMemcpyDeviceToHost));
    ROW_CK(cudaMemcpy(guards+guard,row.out+row.bytes,guard,cudaMemcpyDeviceToHost));
    bool intact=std::all_of(guards,guards+2*guard,[](uint8_t x){return x==0xad;});
    bool ok=!stats[0] && !stats[1] && stats[2] && !ovf && intact;
    if(log || !ok)
        std::fprintf(stderr,"check %s bytes=%d nan=%u different=%u nonzero=%u overflow=%u guards=%s\n",
                     names[v],row.bytes,stats[0],stats[1],stats[2],ovf,intact?"ok":"bad");
    if(v==Broken){ require(intact && stats[1]>0,"negative control failed"); return; }
    require(ok,"invalid output, overflow, guard damage or reference mismatch");
    if(save) {
        uint8_t sample[1024];
        ROW_CK(cudaMemcpy(sample,row.ref,sizeof(sample),cudaMemcpyDeviceToHost));
        require(std::count(sample,sample+sizeof(sample),sample[0])<sizeof(sample),"constant reference");
    }
}


template<bool BT>
void benchmark(int reps, int rounds) {
    for(Test v:{Stock,Strip}) dispatch<BT>(v,true);
    cudaEvent_t start,stop;
    ROW_CK(cudaEventCreate(&start));
    ROW_CK(cudaEventCreate(&stop));
    auto timed=[&](Test v,int count,bool first) {
        ROW_CK(cudaMemsetAsync(row.out,0x7f,row.bytes,row.stream));
        ROW_CK(cudaMemsetAsync(row.ovf,0,sizeof(unsigned),row.stream));
        ROW_CK(cudaEventRecord(start,row.stream));
        for(int i=0;i<count;++i) dispatch<BT>(v);
        ROW_CK(cudaGetLastError());
        ROW_CK(cudaEventRecord(stop,row.stream));
        ROW_CK(cudaEventSynchronize(stop));
        float ms=0;
        ROW_CK(cudaEventElapsedTime(&ms,start,stop));
        validate(v,first && v==Stock,first);
        return 1000.*ms/count;
    };
    timed(Stock,1,true); timed(Strip,1,true);
    if(!BT && row.base.n==1000) { dispatch<BT>(Broken,true); timed(Broken,1,true); }
    if(rounds) {
        timed(Stock,reps,false); timed(Strip,reps,false);
        for(int r=0;r<rounds;++r){
            for(int i=0;i<4;++i){
                Test v=((i==1||i==2) ^ bool(r&1))?Strip:Stock;
                double us=timed(v,reps,false);
                std::printf("%d,%d,%d,%d,%s,%.6f\n",row.base.n,int(BT),r,i,names[v],us);
            }
            std::fflush(stdout);
        }
    }
    ROW_CK(cudaEventDestroy(start));
    ROW_CK(cudaEventDestroy(stop));
}
void cleanup() {
    ROW_CK(cudaStreamDestroy(row.stream));
    ROW_CK(cudaFree(row.alt));
    ROW_CK(cudaFree(row.q)); ROW_CK(cudaFree(row.kv)); ROW_CK(cudaFree(row.bias));
    ROW_CK(cudaFree(row.ovf)); ROW_CK(cudaFree(row.errors));
    ROW_CK(cudaFree(row.ref)); ROW_CK(cudaFree(row.storage));
}
int integer(const char* value, int low, int high) {
    char* end=nullptr;
    errno=0;
    long n=std::strtol(value,&end,10);
    require(!errno && end!=value && !*end && n>=low && n<=high,"invalid numeric argument");
    return int(n);
}
} // namespace

int main(int argc,char** argv) {
    require(argc==4,"reader reps rounds seed");
    int reps=integer(argv[1],1,1000), rounds=integer(argv[2],0,200), seed=integer(argv[3],0,INT_MAX);
    cudaDeviceProp prop{};
    ROW_CK(cudaGetDeviceProperties(&prop,0));
    require(prop.major==9 && prop.minor==0 && prop.multiProcessorCount==132 && prop.sharedMemPerBlockOptin>=paired,"requires Hopper 132 SM");
    std::printf("n,bt,round,order,mode,us\n");
    for(int bt=0;bt<2;bt++) for(int n:{1000,1400,600,800,1200,400}) {
        row = Row{};
        std::fprintf(stderr,"n=%d bt=%d seed=%d reps=%d rounds=%d\n",n,bt,seed,reps,rounds);
        init(n,seed,bt!=0);
        if(bt) benchmark<true>(reps,rounds); else benchmark<false>(reps,rounds);
        cleanup();
    }
    return 0;
}
