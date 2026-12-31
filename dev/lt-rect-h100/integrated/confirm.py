"""Use the production cache and the exact eight-result query in each arm."""
import sys
from pathlib import Path
t=(Path(sys.argv[1])/"af3/src/tricontract.cuh").read_text()
body=t[t.index("inline bool bf16ContractLt("):t.index("// (L: the tokens")]
body=body[:body.index("  const float zero = 0.f;",body.index("  const Plan& pl = it->second;"))]
helpers=t[t.index("inline bool ltOffGridTile201("):t.index("inline void fp8GemmTN(")]
patched="namespace rect {\n"+helpers+body+"  refLt=lt; refOp=pl.op; refL=pl.l; refAlgo=pl.algo; return true;\n}}\n"
assert "pl.ok = rectTook = true" in patched
s=Path("probe.cu").read_text()
s=s.replace('#include "select.inc"','#define CK CHECK\nnamespace stock {\n#include "select.inc"\n}\nusing stock::bf16ContractLt;\nnamespace i8=stock::i8;\n'+patched)
def replace(a,b,mid):
    global s
    s=s[:s.index(a)]+mid+s[s.index(b,s.index(a)+1):]
replace("  void *a,*b,*c","  CHECK(cudaMalloc(&a",r"""
  Algo cand[]={refAlgo,{}};
  if(!rect::bf16ContractLt(ld,size_t(ld)*ld,128,1,nullptr,nullptr,nullptr,n))exit(3);
  cand[1]=refAlgo;
  bool changed=name(cand[0])!=name(cand[1]);
  printf("PLAN,%d,%d,%s,%s\n",n,ld,name(cand[0]).c_str(),name(cand[1]).c_str());
  if(changed && getenv("EXPECT_SAME"))exit(4);
  if(getenv("DRY"))return;
  void *a,*b,*c,*d; float* scalar; int* dif;
""")
init=s[s.index("  init<<<"):s.index("  auto run=")]
s=s.replace(init,"")
replace("  CHECK(run(refAlgo,c));","    CHECK(cudaMemset(dif,", "  for(int iter=0;iter<2;iter++){\n"+init+"""
    CHECK(run(cand[0],c)); CHECK(cudaMemset(d,0x6f,bytes)); CHECK(run(cand[1],d));
""")
replace("    if(x){fprintf","  cudaEvent_t start",r"""
    printf("CHECK,%d,%u,%d\n",n,seed,x);
    if(x)exit(5);
    seed+=37911;
  }
  if(changed){
""")
replace("  std::vector<int> perm;","  CHECK(cudaEventDestroy(start))",r"""
    for(int r=0;r<rounds;r++)for(int p=0;p<4;p++){
      int j=((p==1||p==2) ^ (r&1));
      printf("TIME,%d,%d,%d,%d,%.5f\n",n,r,p,j,time(j,loops));
    }
""")
s=s.replace("  for(void* p:","  }\n  fflush(stdout);\n  for(void* p:").replace("time(0,std::max","time(1,std::max").replace("450000/warm","650000/warm")
s=s[:s.index("int main(")]+r"""
int main(int argc,char**argv){
  if(argc!=4)return 1;
  cudaDeviceProp dev;
  CHECK(cudaGetDeviceProperties(&dev,0));
  fprintf(stderr,"device %s sm %d.%d count %d\n",dev.name,dev.major,dev.minor,dev.multiProcessorCount);
  if(dev.major!=9 || dev.minor!=0 || dev.multiProcessorCount!=132 || CUBLAS_VERSION!=130300 || cublasLtGetVersion()!=130300)return 2;
  fprintf(stderr,"cuBLAS %d %zu\n",CUBLAS_VERSION,cublasLtGetVersion());
  for(int m=624;m<=1440;m+=16)probe(16,m,(m+63)/64*64,atoi(argv[1]),atoi(argv[2]),atoi(argv[3]));
}
"""
Path("pair.cu").write_text(s)
