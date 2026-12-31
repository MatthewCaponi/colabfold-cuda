#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <tuple>
#include <vector>
#define CB(x) do { auto e=(x); if(e!=0){fprintf(stderr,"failure %d code %d\n",__LINE__,(int)e);exit(2);} }while(0)
#define LF_TLS thread_local
bool hopperKernels(){return true;}
cublasLtHandle_t refLt;
cublasLtMatmulDesc_t refOp;
cublasLtMatrixLayout_t refL;
cublasLtMatmulAlgo_t refAlgo;
int channels,query;
uint32_t attr(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoConfigAttributes_t k){
  uint32_t v=0;size_t sz=0;
  CB(cublasLtMatmulAlgoConfigGetAttribute(&a,k,&v,sizeof(v),&sz));
  if(sz!=sizeof(v))exit(6);
  return v;
}
void row(int want,int got,int pos,const cublasLtMatmulAlgo_t& a,size_t ws){
  printf("%d,%zu,%s,%d,%d,%d,%d,%d,%u,%u,%u,%u,%zu\n",CUBLAS_VERSION,cublasLtGetVersion(),
    getenv("AF3_TC16_LT_OFFGRID")?getenv("AF3_TC16_LT_OFFGRID"):"default",
    channels,query,want,got,pos,attr(a,CUBLASLT_ALGO_CONFIG_ID),attr(a,CUBLASLT_ALGO_CONFIG_TILE_ID),
    attr(a,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION),attr(a,CUBLASLT_ALGO_CONFIG_SPLITK_NUM),ws);
}
template<class H,class Op,class L,class P>
cublasStatus_t traced(H h,Op op,L a,L b,L c,L d,P pref,int want,cublasLtMatmulHeuristicResult_t *r,int *got){
  auto e=cublasLtMatmulAlgoGetHeuristic(h,op,a,b,c,d,pref,want,r,got);
  if(e!=CUBLAS_STATUS_SUCCESS)exit(3);
  ++query;
  for(int i=0;i<*got;++i){
    if(r[i].state!=CUBLAS_STATUS_SUCCESS)exit(4);
    row(want,*got,i+1,r[i].algo,r[i].workspaceSize);
  }
  return e;
}
#define cublasLtMatmulAlgoGetHeuristic traced
#include "select.inc"
#undef cublasLtMatmulAlgoGetHeuristic
int main(){
  int sms=0;
  CB(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
  if(sms!=132||cublasLtGetVersion()!=CUBLAS_VERSION)return 5;
  for(int k:{128,64}){
    channels=k;query=0;
    constexpr int ld=1408;
    if(!bf16ContractLt(ld,size_t(ld)*ld,k,1.f,nullptr,nullptr,nullptr,1360))return 7;
    row(0,0,0,refAlgo,0);
  }
}
