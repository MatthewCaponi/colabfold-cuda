// 16x16 dense, KR=3. Each warp owns one row, then one column.
struct Axis { CUtensorMap Q,K,V; half *bias; };
struct Mapped {
    Axis row,col;
    CUtensorMap P15,P1,D;
    const int8_t *rowWb;
};
constexpr int smBoth=232448;
#include "project.cuh"
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)

__device__ __forceinline__ void issue3(const CUtensorMap* m, uint32_t addr, uint64_t* b,int x,int y,int z) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];"
              :: "r"(addr),"l"(m),"r"(tr90::su(b)),"r"(x),"r"(y),"r"(z):"memory");
}
__device__ __forceinline__ void send3(const CUtensorMap* m, uint32_t addr,int x,int y,int z) {
    asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
              :: "l"(m),"r"(addr),"r"(x),"r"(y),"r"(z):"memory");
}
__device__ __forceinline__ void pairStore(const Mapped &o,uint32_t base,int I,int J){
    #pragma unroll
    for(int h=0;h<2;h++){
        send3(&o.P15,base+32768*h,64*h,J,I);
        send3(&o.P1,base+32768*h+30720,64*h,J+15,I);
    }
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
__device__ __forceinline__ uint32_t spos(int r,int c) {return c==15?240+r:15*r+c;}
__device__ __forceinline__ void colGather(const rowcol8_90::ParamsGC8& p,int b0,int c,
        uint32_t base,uint32_t (&ax8)[4][4],float &invA,float &invB) {
    const int lane=threadIdx.x&31, q=lane&3, rl=lane>>2;
    uint32_t p0[16],p1[16];
    uint32_t s=spos(lane&15,c);
    #pragma unroll
    for (int k=0;k<8;k++) {
        const uint32_t ch=2*(k&3)+(lane>>4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
             : "=r"(p0[2*k]),"=r"(p1[2*k]),"=r"(p0[2*k+1]),"=r"(p1[2*k+1])
             : "r"(base+(k>>2)*32768+s*128+16*(ch^(s&7))):"memory");
    }
    // Match the column kernel's zero-filled global OOB load after the row store.
    if (b0+16>p.n) {
        #pragma unroll
        for(int j=0;j<16;j++){
            if(b0+rl>=p.n) p0[j]=0;
            if(b0+rl+8>=p.n) p1[j]=0;
        }
    }
    #include "col.inc"
}

#endif
template<int PM,bool PK,bool SERIAL=true>
__global__ void __launch_bounds__(512,1) both(const __grid_constant__ tout90::ParamsTG p,
                        const __grid_constant__ rowcol8_90::ParamsGC8 pc,
                        const __grid_constant__ Mapped o) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    using namespace tout90;
    using namespace tr90;
    constexpr int PROD_MODE=PM,KR=3,KS=8;
    constexpr bool TG_OPT=true,E8=true,KVRND=false,QKV8=true,isEdge=true;
    extern __shared__ __align__(1024) uint8_t sm[];
    uint32_t sbase=su(sm);
    const int tid=threadIdx.x, wg=tid>>7, w=tid>>5, wiw=w&3, lane=tid&31, g=lane>>2, q=lane&3;
    const uint32_t rl=16*wiw+g;
    uint8_t *wr=sm+131072, *wc=wr+50176;
    auto bars=reinterpret_cast<uint64_t*>(sm+231424);
    auto sObH=reinterpret_cast<uint32_t*>(sm+231488);
    auto sGbH=sObH+64, sSd=sGbH+64;
    auto sc=reinterpret_cast<float*>(sSd+64);
    if (tid==0) {
        for(int s=0;s<6;++s)barInit(bars+s,1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        barExpect(bars,131072);
        tma3(sbase+98304,&p.mwo,bars,0,0);
        tma3(sbase+114688,&p.mwg,bars,0,0);
        #pragma unroll
        for(int s=0;s<3;++s) {
            tma3(su(wr)+s*16384,&p.mwqkv,bars,0,s*128);
            tma3(su(wc)+s*16384,&pc.mwqkv,bars,0,s*128);
        }
    }
    if (tid<64) {
        sObH[tid]=tr90::packH(p.bc[2*tid],p.bc[2*tid+1]);
        sGbH[tid]=tr90::packH(0.5f*p.bi[2*tid],0.5f*p.bi[2*tid+1]);
        if constexpr(PM==3)sSd[tid]=tr90::packH(p.i8D[2*tid],p.i8D[2*tid+1]);
        const auto in=tid<32?o.rowWb:pc.wbKm;
        auto out=tid<32?wr:wc;
        const auto v=__ldg(reinterpret_cast<const uint4*>(in)+lane);
        #pragma unroll
        for(int d=0;d<2;d++){
            int r=2*(lane/8)+d;
            *reinterpret_cast<uint4*>(out+49152+r*128+16*((lane%8)^r))=v;
        }
    }
    if(tid<32) {
        int z=tid&15;
        float f=z<4?(tid<16?p.q8s:pc.q8s)*1.14f:z<8?4.f*1.14f:z<12?0.0625f*1.14f:1.4426950408889634f;
        sc[tid]=(tid<16?p.g_gin[z]:pc.dSc[z])*f;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const int n=p.L,T=pc.T,M=4*T;
    const uint32_t wolo=(uint32_t)desc(sbase+98304),wglo=(uint32_t)desc(sbase+114688);
    const uint32_t dhi=uint32_t(desc(sbase+98304)>>32);
    const uint32_t e8kgH=tr90::packH(zs::lo(p.e8kg),zs::lo(p.e8kg)),e8ioH=tr90::packH(p.e8io,p.e8io);
    const float epsScaled=p.dEpsScaled?*p.dEpsScaled:1e-5f;
    const uint32_t uProd=sbase+65536+wg*8192;
    uint8_t *y0=sm+wg*24576,*y1=y0+8192,*y2=y1+8192;
    int phase=0;
    for(int t=blockIdx.x;t<M*M;t+=gridDim.x){
        const int I=(t/M)*16, J=(t%M)*16;
        const int i=I+wg*4, j0=J;
        // A 15+1 split makes a column gather hit distinct banks within each octet.
        auto pairIn=[&](int I,int J){
        if(tid==0){
            barExpect(bars+1,65536);
            #pragma unroll
            for(int h=0;h<2;h++){
                issue3(&o.P15,sbase+32768*h,bars+1,64*h,J,I);
                issue3(&o.P1,sbase+32768*h+30720,bars+1,64*h,J+15,I);
            }
        }
        };
        auto prodIn=[&](int i,int J){
        if((tid&127)==0){
            barExpect(bars+2+wg,8192);
            issue3(&o.D,uProd,bars+2+wg,J,i,0);
        }
        };
        if(t==(int)blockIdx.x||!SERIAL)pairIn(I,J);
        if(t==(int)blockIdx.x||SERIAL)prodIn(i,J);
        if(t==(int)blockIdx.x)barWait(bars,0);
        barWait(bars+1,phase);
        barWait(bars+2+wg,phase);
        phase^=1;
        uint32_t rowAx[4][4],colAx[4][4];
        float rA0,rB0,cA,cB;
        {
            auto &ax8=rowAx;
            float &invA=rA0,&invB=rB0;
            #include "math.inc"
        }
        auto tmp=sm+65536+wg*8192;
        project<PK,true>(o.row,i,J,n,T,rowAx,rA0,rB0,wr,sc,tmp,tmp,tmp);
        colGather(pc,I,w,sbase,colAx,cA,cB);
        if(!(tid&127))asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
        __syncthreads();
        const int tn=t+gridDim.x;
        if(tn<M*M){
            int ni=(tn/M)*16,nj=(tn%M)*16;
            if constexpr(SERIAL)pairIn(ni,nj);
            else prodIn(ni+4*wg,nj);
        }
        // All 64 KiB of pair or 32 KiB of product load during column work.
        if constexpr(SERIAL)project<PK,true>(o.col,J+4*wg,I,n,T,colAx,cA,cB,wc,sc+16,tmp,tmp,tmp);
        else {
            auto t0=sm+16384*wg;
            project<PK,false,true>(o.col,J+4*wg,I,n,T,colAx,cA,cB,wc,sc+16,t0,t0+8192,t0);
        }
        if(!(tid&127))asm volatile("cp.async.bulk.wait_group.read 0;":::"memory");
        __syncthreads();
    }
#endif
}
