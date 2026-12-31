"""Use the checked-out production selectors. Extract rather than reimplement."""
import sys
from pathlib import Path
root = Path(sys.argv[1]) if len(sys.argv)>1 else Path("../src")
text = (root / "af3/src/tricontract.cuh").read_text(encoding="utf-8")
def section(a,b):
    start=text.index(a)
    return text[start:text.index(b,start)]
helpers=section("inline bool ltOffGridTile201(", "inline void fp8GemmTN(")
b=section("inline bool bf16ContractLt(", "// (L: the tokens")
b=b[:b.index("  const float zero = 0.f;", b.index("  const Plan& pl = it->second;"))]
b+='  refLt = lt; refOp=pl.op; refL=pl.l; refAlgo=pl.algo; return true;\n}\n'
i=section("struct Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t l; cublasLtMatmulAlgo_t algo; bool valid; uint32_t tile;", "// pass 0: is there a plan")
out=helpers+b+"\nnamespace i8 {\nstatic constexpr int CH=128;\ninline bool sayEnv(){return false;}\n"+i+"\n}\n"
assert "it->second.valid" in out and "#include" not in out
Path("select.inc").write_text(out,encoding="utf8")
