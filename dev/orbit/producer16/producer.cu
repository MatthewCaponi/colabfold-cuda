// Isolated producer screen. No prediction inputs. See README for timing boundaries.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda/annotated_ptr>
#include <array>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
#include <cuda_fp16.h>
#define asU32 asU32OrbitReader
#include "row_src.cuh"
#undef asU32
#define AF3_Z_F16 1
#include "tout90_kernels.cuh"
#include "rowcol8_90.cuh"
#include "candidate.cuh"
#include "setup.h"

namespace test {
using U=cuuint64_t;
constexpr int sms=132;
void ok(bool v,const char *s){ if(!v){std::fprintf(stderr,"FAILED %s\n",s);std::abort();} }

Mapped mapping(Buff &b){
    Mapped o{};
    const U n=b.r.L,T=b.c.T,RT=(n/4)*T,Lp=b.r.Lp;
    o.rowWb=b.rowWb;
    auto sw=CU_TENSOR_MAP_SWIZZLE_128B;
    auto ns=CU_TENSOR_MAP_SWIZZLE_NONE;
    auto u8=CU_TENSOR_MAP_DATA_TYPE_UINT8;
    auto u32=CU_TENSOR_MAP_DATA_TYPE_UINT32;
    auto f=CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    o.P15=map<3>(f,b.pair,{128,n,n},{256,256*n},{64,15,16},sw);
    o.P1=map<3>(f,b.pair,{128,n,n},{256,256*n},{64,1,16},sw);
    o.D=map<3>(u8,b.prod,{n,n,128},{Lp,Lp*Lp},{16,4,128},ns);
    auto axis=[&](Axis &a,uint8_t *out){
        if(b.r.qPk) a.Q=map<4>(u8,out,{32,n,n,4},{32,n*32,n*n*32},{32,16,4,4},CU_TENSOR_MAP_SWIZZLE_32B);
        else a.Q=map<3>(u8,out,{128,n,n},{128,n*128},{128,16,4},sw);
        auto kv=out+b.qbytes;
        a.K=map<4>(u32,kv,{128,4,8*RT,4},{512,2048,16384*RT},{128,1,4,4},ns);
        a.V=map<4>(u32,kv,{32,4,32*RT,4},{128,512,16384*RT},{32,1,16,4},ns);
        a.bias=reinterpret_cast<half*>(kv+b.kvbytes);
    };
    axis(o.row,b.ro);axis(o.col,b.co);
    return o;
}
struct State{
    Buff b;
    Mapped o;
    uint8_t *pair{},*r{},*c{},*read{},*readRef{};
    unsigned *errors{};
    progressive_row::Params p{};
};
constexpr int rs=3*51200+2048+2*32768+10*8;
constexpr int cs=rowcol8_90::detail::LayGC8_Opt::SMEM;
#define ATTR(k,b) CK(cudaFuncSetAttribute(k,cudaFuncAttributeMaxDynamicSharedMemorySize,b))
template<bool init> void reader(State& s,int kind) {
    using namespace progressive_row;
    #define READ(K) do {if constexpr(init) {ATTR((K<48,true,124,true,true,true,true,2,true>),rs);} \
        else K<48,true,124,true,true,true,true,2,true><<<sms,640,rs>>>(s.p);}while(0)
    if(!kind) READ(streamRows8_4x4K); else READ(stripK);
    #undef READ
}
void init(State& s,int n,int seed,int pm){
    auto &b=s.b;
    setup(b,n,seed,pm);
    s.o=mapping(b);
    CK(cudaMalloc(&s.pair,b.pairbytes)); CK(cudaMalloc(&s.r,b.bytes)); CK(cudaMalloc(&s.c,b.bytes));
    CK(cudaMalloc(&s.errors,13*4));
    if(n==1000){
        CK(cudaMalloc(&s.read,b.qbytes+512)); CK(cudaMalloc(&s.readRef,b.qbytes));
        CK(cudaMemset(s.read,0xcd,b.qbytes+512));
        auto &p=s.p;
        p.n=p.rows=n;p.heads=4;p.out=s.read+256;
        p.outRowStride=n*128;p.outPosStride=128;p.outSc=1.f;p.vsub=3.f;
        p.noGate=p.use195=p.k8t=p.kv8p=p.pv8t=p.out8=p.biasT=true;
        p.pv8Th=12.5f;p.kvf=1;p.pvOvf=b.ovf;p.qHp=n;p.qOrd=p.qHint=1;
        p.mb=map<3>(CU_TENSOR_MAP_DATA_TYPE_FLOAT16,b.c.bias,{1024,1000,4},{2048,2048000},{64,64,1},CU_TENSOR_MAP_SWIZZLE_128B);
        p.mk8t=map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT8,b.co+b.qbytes,{128,128*4000,4},{128,16384*4000},{128,128,1},CU_TENSOR_MAP_SWIZZLE_NONE);
        p.mq8=map<3>(CU_TENSOR_MAP_DATA_TYPE_UINT8,b.co,{32,1000,4000},{32,32000},{32,64,4},CU_TENSOR_MAP_SWIZZLE_32B);
        p.items=4000;
        ok(progressive_row::fillSplit16(p,sms,16),"split16");
        progressive_row::fillItemDiv(p,sms,4,0,0,250,1);
        reader<true>(s,0);reader<true>(s,1);
    }
}
void cleanup(State& s){
    if(s.read){CK(cudaFree(s.read));CK(cudaFree(s.readRef));}
    CK(cudaFree(s.pair));CK(cudaFree(s.r));CK(cudaFree(s.c));CK(cudaFree(s.errors));
    release(s.b);
}
template<int PM,bool PK,bool init> void bench(State& s,int kind){
    const auto &b=s.b;
    constexpr int smR=tout90::LayTG_<3,true,true,8192>::SMEM+(PM==3?256:0);
    #define ROW tout90::toutGin90K<true,true,3,true,true,2,false,true,3,PM,false,false,true,false,PK,3>
    #define COL rowcol8_90::detail::ginColOnly90K8<true,false>
    if constexpr(init){
        ATTR((ROW),smR);ATTR((COL),cs);
        ATTR((both<PM,PK,true>),smBoth);ATTR((both<PM,PK,false>),smBoth);
    } else if(!kind){
        ROW<<<sms,384,smR>>>(b.r);
        COL<<<sms,512,cs>>>(b.c);
    } else if(kind==1) both<PM,PK,true><<<sms,512,smBoth>>>(b.r,b.c,s.o);
    else both<PM,PK,false><<<sms,512,smBoth>>>(b.r,b.c,s.o);
    #undef ROW
    #undef COL
}

// For candidate output, map the destination vector to the reference. No
// approximation, no masked tail. K and the unpadded queries must be identical.
__global__ void verify(const uint8_t* got,const uint8_t* ref,int bytes,int qb,int kb,bool strip,unsigned *e){
    unsigned dif[4]={}, nan=0,nz=0;
    for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<bytes;i+=blockDim.x*gridDim.x){
        int j=i, off=i-qb;
        int part=off<0?0:off>=kb?3:1+((off>>13)&1);
        if(strip&&part==2){
            int h=off&8191,c=(h/2048)*8+((h/16)%8),r=(h/512)%4,s=(h/128)%4;
            j=qb+(off&~8191)+2048*(c/8)+512*r+64*(c%8)+16*(s^((c/2)%4))+h%16;
        }
        unsigned x=got[i];
        dif[part]+=x!=ref[j];
        if(part==0) {nan+=(x&127)==127; nz+=(x&127)!=0;}
    }
    for(int k=0;k<4;k++)if(dif[k])atomicAdd(e+k,dif[k]);
    if(qb==bytes){if(nan)atomicAdd(e+4,nan);if(nz)atomicAdd(e+5,nz);}
}
void guards(const uint8_t* p,int n){
    uint8_t g[512];
    CK(cudaMemcpy(g,p-256,256,cudaMemcpyDeviceToHost));CK(cudaMemcpy(g+256,p+n,256,cudaMemcpyDeviceToHost));
    for(auto x:g)ok(x==0xcd,"guard");
}
void check(State& s,int kind,bool save,bool verbose) {
    auto &b=s.b;
    auto n=b.r.L;
    CK(cudaDeviceSynchronize());
    if(save){
        CK(cudaMemcpy(s.pair,b.pair,b.pairbytes,cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(s.r,b.ro,b.bytes,cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(s.c,b.co,b.bytes,cudaMemcpyDeviceToDevice));
        if(s.read)CK(cudaMemcpy(s.readRef,s.read+256,b.qbytes,cudaMemcpyDeviceToDevice));
    }
    guards(b.pair,b.pairbytes);guards(b.ro,b.bytes);guards(b.co,b.bytes);
    if(s.read)guards(s.read+256,b.qbytes);
    CK(cudaMemset(s.errors,0,13*4));
    verify<<<1024,256>>>(b.pair,s.pair,b.pairbytes,0,0,false,s.errors);
    verify<<<1024,256>>>(b.ro,s.r,b.bytes,b.qbytes,b.kvbytes,kind!=0,s.errors+4);
    verify<<<1024,256>>>(b.co,s.c,b.bytes,b.qbytes,b.kvbytes,kind!=0,s.errors+8);
    unsigned h[13],ovf;
    CK(cudaMemcpy(h,s.errors,sizeof(h),cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&ovf,b.ovf,4,cudaMemcpyDeviceToHost));
    int diff=h[3];for(int i=4;i<12;i++)diff+=h[i];
    if(diff||ovf||verbose)
        fprintf(stderr,"n=%d arm=%d delta pair %u row QKVB %u %u %u %u col QKVB %u %u %u %u ovf %u\n",
            n,kind,h[3],h[4],h[5],h[6],h[7],h[8],h[9],h[10],h[11],ovf);
    ok(!diff&&!ovf,"producer");
    if(s.read){
        CK(cudaMemset(s.errors,0,32));
        verify<<<1024,256>>>(s.read+256,s.readRef,b.qbytes,b.qbytes,0,false,s.errors);
        CK(cudaMemcpy(h,s.errors,32,cudaMemcpyDeviceToHost));
        if(verbose||h[0]||h[4]||!h[5])fprintf(stderr,"BT=1 arm=%d diff %u NaN %u nonzero %u\n",kind,h[0],h[4],h[5]);
        ok(!h[0]&&!h[4]&&h[5],"BT1 reader");
    }
}
template<int PM,bool PK> void run(int n,int seed,int rounds,int reps){
    State s{}; init(s,n,seed,PM); auto &b=s.b;
    bench<PM,PK,true>(s,0);
    fprintf(stderr,"producer n=%d pm=%d seed=%d checked=%zu\n",n,PM,seed,b.pairbytes+2*b.bytes);
    cudaEvent_t start[32],end[32],read[32];
    for(int k=0;k<reps;k++){CK(cudaEventCreate(start+k));CK(cudaEventCreate(end+k));CK(cudaEventCreate(read+k));}
    auto measure=[&](int kind,int round,int order,int count,bool save,bool verbose){
        CK(cudaMemset(b.ovf,0,4));
        if(round<0){
            CK(cudaMemset(b.ro,save?0xaa:0x55,b.bytes));CK(cudaMemset(b.co,save?0xaa:0x55,b.bytes));
            if(s.read)CK(cudaMemset(s.read+256,0x7f,b.qbytes));
        }
        for(int k=0;k<count;k++){
            CK(cudaMemcpyAsync(b.pair,b.initPair,b.pairbytes,cudaMemcpyDeviceToDevice));
            CK(cudaEventRecord(start[k]));
            bench<PM,PK,false>(s,kind);
            CK(cudaEventRecord(end[k]));
            if(s.read){reader<false>(s,kind); CK(cudaEventRecord(read[k]));}
        }
        CK(cudaGetLastError());
        check(s,kind,save,verbose);
        if(round>=0){
            double t=0,r=0;
            for(int k=0;k<count;k++){
                float d=0; CK(cudaEventElapsedTime(&d,start[k],end[k])); t+=d;
                if(s.read){CK(cudaEventElapsedTime(&d,end[k],read[k]));r+=d;}
            }
            printf("%d,%d,%d,%d,%d,%d,%d,%.6f,%.6f\n",seed,n,PM,round,order,kind,count,t*1000/count,r*1000/count);
        }
    };
    measure(0,-1,0,1,true,true);
    for(int k=0;k<3;k++)measure(k,-1,0,1,false,true);
    if(rounds)for(int k=0;k<3;k++)measure(k,-1,0,reps,false,false);
    int perm[6][3]={{0,1,2},{2,0,1},{1,2,0},{2,1,0},{1,0,2},{0,2,1}};
    for(int k=0;k<rounds;k++){
        for(int j=0;j<6;j++)measure(perm[(k+seed)%6][j<3?j:5-j],k,j,reps,false,false);
        fflush(stdout);
    }
    for(int k=0;k<reps;k++){CK(cudaEventDestroy(start[k]));CK(cudaEventDestroy(end[k]));CK(cudaEventDestroy(read[k]));}
    cleanup(s);
}
}
int main(int argc,char **argv){
    using namespace test;
    ok(argc==4,"usage producer seed rounds repetitions");
    int seed=atoi(argv[1]),rounds=atoi(argv[2]),reps=atoi(argv[3]);
    ok(reps>=1&&reps<=32&&rounds>=0,"counts");
    puts("seed,n,pm,round,order,arm,calls,producer_us,reader_us");
    for(int a=0;a<2;++a){
        int pm=((seed+a)&1)?2:3;
        if(pm==3){run<3,false>(800,seed,rounds,reps);run<3,true>(1000,seed,rounds,reps);run<3,true>(1200,seed,rounds,reps);}
        else {run<2,true>(1200,seed,rounds,reps);run<2,true>(1000,seed,rounds,reps);run<2,false>(800,seed,rounds,reps);}
    }
}
