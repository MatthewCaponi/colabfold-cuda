#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>
#define CHECK(x) do { auto status_=(x); if(status_!=0){fprintf(stderr,"line %d: %s = %d\n",__LINE__,#x,(int)status_);exit(1);} }while(0)
#define CB CHECK
#define LF_TLS thread_local
bool hopperKernels(){return true;}
using Algo=cublasLtMatmulAlgo_t;
cublasLtHandle_t refLt;
cublasLtMatmulDesc_t refOp;
cublasLtMatrixLayout_t refL;
Algo refAlgo;
#include "select.inc"

__global__ void init(void *dst, size_t s, unsigned seed, bool small){
  size_t k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k>=s)return;
  unsigned r=k+seed;
  r=(r^(r>>16))*0x7feb352du;
  r=(r^(r>>15))*0x846ca68bu;
  r^=r>>16;
  if(small) ((signed char*)dst)[k]=(int)(r%57)-28;
  else ((__nv_bfloat16*)dst)[k]=__float2bfloat16(((int)(r%2049)-1024)*0.000137f);
}
__global__ void compare(const uint4* p,const uint4* q,size_t count,int* dif){
  size_t k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k<count){
    uint4 x=p[k], y=q[k];
    if((x.x^y.x)|(x.y^y.y)|(x.z^y.z)|(x.w^y.w))atomicAdd(dif,1);
  }
}
int field(const Algo &a,cublasLtMatmulAlgoConfigAttributes_t attr){
  uint32_t x=0; size_t n=0;
  CHECK(cublasLtMatmulAlgoConfigGetAttribute(&a,attr,&x,attr==CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID?2:4,&n));
  return x;
}
std::string name(const Algo &a){
  char s[128];
  snprintf(s,sizeof(s),"%d/%d/%d/%d/%d/%d",field(a,CUBLASLT_ALGO_CONFIG_ID),field(a,CUBLASLT_ALGO_CONFIG_TILE_ID),
    field(a,CUBLASLT_ALGO_CONFIG_STAGES_ID),field(a,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION),
    field(a,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID),field(a,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING));
  return s;
}
void probe(int bits,int n,int ld,int loops,int rounds,unsigned seed){
  const bool small=bits==8;
  const size_t count=size_t(ld)*ld*128, bytes=count*(small?1:2);
  if(small){
    auto p=i8::plan(refLt,ld,size_t(ld)*ld,128,n);
    if(!p){fprintf(stderr,"No s8 plan %d/%d\n",n,ld); return;}
    refOp=p->op;refL=p->l;refAlgo=p->algo;
  } else if(!bf16ContractLt(ld,size_t(ld)*ld,128,1,nullptr,nullptr,nullptr,n))return;
  void *a,*b,*c,*d; float* scalar; int* dif;
  CHECK(cudaMalloc(&a,bytes)); CHECK(cudaMalloc(&b,bytes));
  CHECK(cudaMalloc(&c,bytes)); CHECK(cudaMalloc(&d,bytes));
  CHECK(cudaMalloc(&scalar,8)); CHECK(cudaMalloc(&dif,4));
  const float z[2]={small?0.0037f:1.0f,0.0f};
  CHECK(cudaMemcpy(scalar,z,8,cudaMemcpyHostToDevice));
  init<<<(count+255)/256,256>>>(a,count,seed,small);
  init<<<(count+255)/256,256>>>(b,count,seed+0x691234ff,small);
  CHECK(cudaMemset(c,0x6f,bytes));
  auto run=[&](const Algo& op,void* out){return cublasLtMatmul(refLt,refOp,small?scalar:z,
    a,refL,b,refL,small?scalar+1:z+1,out,refL,out,refL,&op,nullptr,0,nullptr);};
  CHECK(run(refAlgo,c));
  cublasLtMatmulPreference_t pref;
  CHECK(cublasLtMatmulPreferenceCreate(&pref));
  const size_t zero=0;
  CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&zero,sizeof(zero)));
  cublasLtMatmulHeuristicResult_t res[32]; int got=0;
  CHECK(cublasLtMatmulAlgoGetHeuristic(refLt,refOp,refL,refL,refL,refL,pref,32,res,&got));
  CHECK(cublasLtMatmulPreferenceDestroy(pref));
  std::vector<Algo> cand;
  std::vector<std::string> names;
  auto add=[&](Algo al){
    if(field(al,CUBLASLT_ALGO_CONFIG_SPLITK_NUM)>1)return;
    cublasLtMatmulHeuristicResult_t chk{};
    auto st=cublasLtMatmulAlgoCheck(refLt,refOp,refL,refL,refL,refL,&al,&chk); if(cand.empty())fprintf(stderr,"BASE %s check %d state %d ws %zu\n",name(al).c_str(),st,chk.state,chk.workspaceSize); if(st || chk.state)return;
    std::string id=name(al);
    if(std::find(names.begin(),names.end(),id)!=names.end())return;
    CHECK(cudaMemset(d,0x6f,bytes));
    if(run(al,d)!=CUBLAS_STATUS_SUCCESS)return;
    CHECK(cudaMemset(dif,0,4));
    compare<<<(bytes/16+255)/256,256>>>((const uint4*)c,(const uint4*)d,bytes/16,dif);
    int x=0;CHECK(cudaMemcpy(&x,dif,4,cudaMemcpyDeviceToHost));
    if(x){fprintf(stderr,"DIFF %d %d %s blocks %d\n",bits,n,id.c_str(),x);return;}
    names.push_back(id);cand.push_back(al);
  };
  add(refAlgo);
  if(cand.empty())exit(2);
  for(int i=-1;i<got;i++){
    if(i>=0&&(res[i].state!=CUBLAS_STATUS_SUCCESS||res[i].workspaceSize))continue;
    Algo al=i<0?refAlgo:res[i].algo;
    int tile=field(al,CUBLASLT_ALGO_CONFIG_TILE_ID);
    add(al);
    if(i>=0 && tile!=201&&tile!=184&&tile!=30&&tile!=29&&tile!=20&&tile!=197&&tile!=24&&tile!=31)continue;
    for(uint16_t shape:{CUBLASLT_CLUSTER_SHAPE_1x1x1,CUBLASLT_CLUSTER_SHAPE_1x2x1,CUBLASLT_CLUSTER_SHAPE_2x1x1}){
      Algo e=al;
      if(cublasLtMatmulAlgoConfigSetAttribute(&e,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,&shape,sizeof(shape))==CUBLAS_STATUS_SUCCESS)add(e);
    }
  }
  fprintf(stderr,"validated bits=%d n=%d ld=%d choices=%zu base=%s\n",bits,n,ld,cand.size(),names[0].c_str());
  cudaEvent_t start,end; CHECK(cudaEventCreate(&start));CHECK(cudaEventCreate(&end));
  auto time=[&](int j,int k){
    CHECK(cudaEventRecord(start));
    for(int u=0;u<k;u++) CHECK(run(cand[j],d));
    CHECK(cudaEventRecord(end)); CHECK(cudaEventSynchronize(end));
    float ms=0;CHECK(cudaEventElapsedTime(&ms,start,end));return ms*1000/k;
  };
  double warm=time(0,16);
  time(0,std::max(10,int(450000/warm)));
  std::vector<int> perm;
  for(int i=1;i<(int)cand.size();i++)perm.push_back(i);
  std::mt19937 gen(seed);
  for(int r=0;r<rounds;r++){
    if(r%2==0)std::shuffle(perm.begin(),perm.end(),gen);
    else std::reverse(perm.begin(),perm.end());
    for(int j=-1;j<=(int)perm.size();j++){
      int i=(j==-1||j==(int)perm.size())?0:perm[j];
      float us=time(i,loops);
      printf("%d,%d,%d,%d,%u,%d,%d,%d,%s,%.4f\n",bits,n,ld,loops,seed,r,j,i,names[i].c_str(),us);
    }
    fflush(stdout);
  }
  CHECK(cudaEventDestroy(start));CHECK(cudaEventDestroy(end));
  for(void* p:{a,b,c,d,(void*)scalar,(void*)dif})CHECK(cudaFree(p));
}
int main(int argc,char** argv){
  fprintf(stderr,"cuBLASLt %zu, clusters 1x1=%d 1x2=%d 2x1=%d\n",cublasLtGetVersion(),
    CUBLASLT_CLUSTER_SHAPE_1x1x1,CUBLASLT_CLUSTER_SHAPE_1x2x1,CUBLASLT_CLUSTER_SHAPE_2x1x1);
  puts("bits,m,ld,loops,seed,round,pos,choice,config,us");
  if(argc<5)return 2;
  for(int i=4;i<argc;i++){
    int b,m,ld;
    if(sscanf(argv[i],"%d:%d:%d",&b,&m,&ld)!=3||!(b==8||b==16)||m<512||m>ld||ld>2112||ld%16||m%16)return 2;
    probe(b,m,ld,atoi(argv[1]),atoi(argv[2]),atoi(argv[3]));
  }
}
