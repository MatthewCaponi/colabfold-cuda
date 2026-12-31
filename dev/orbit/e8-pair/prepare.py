"""Extract the native dense E8 T1/pair kernels, planner, bias packer and tensor map setup."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "af3/src"
HELPER = HERE / "helpers.cuh"
BLOB = "6df46cc251d2812ea103add9c7206886f397616a"

def read(p):
    return p.read_text(encoding="utf-8")

def part(s, start, end):
    a = s.index(start)
    return s[a:s.index(end, a)]

def prepare():
    atom = read(SRC/"atom.cuh")
    b = atom.encode()
    blob = hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
    if blob != BLOB:
        raise ValueError(f"Unexpected atom.cuh {blob}. Review before repinning.")
    tc = read(SRC/"flash_tc5.cuh")
    code = part(atom, "namespace atomwg {", "}  // namespace atomwg") + "}  // namespace atomwg\n"
    assert "#include" not in code
    encoder = part(tc, "using EncodeFn = CUresult", "inline CUtensorMap map4(")
    maps = (part(atom, "atomwg::ParamsE8 wp8{};", "static const bool wgPfEnv")
            + part(atom, "const auto mPair = tc5a::map3(", "if (wgUseOrd0)"))
    assert maps.count("tc5a::map3(") == 2
    pack = part(atom, "__global__ void packAtomPairLogitsMMAK_H2(", "inline void packAtomPairLogitsMMA(")
    log2e = part(read(SRC/"flash.cuh"), "constexpr float LOG2E =", "\n")
    unit = read(HERE/"harness.cu.in")
    for key, value in {"BLOB":blob, "HELPERS":read(HELPER), "KERNELS":code, "ENCODER":encoder,
                       "MAPS":maps, "PACKER":log2e+"\n"+pack}.items():
        assert unit.count("@"+key+"@") == 1
        unit = unit.replace("@"+key+"@", value)
    (HERE/"e8.cu").write_bytes(unit.encode())
    manifest = "".join(hashlib.sha256((HERE/f).read_bytes()).hexdigest()+"  "+f+"\n"
                       for f in ["e8.cu","run.sh","summary.py"])
    (HERE/"source.sha256").write_bytes(manifest.encode())
    print("atom.cuh", blob)
    print(manifest, end="")

if __name__ == "__main__":
    prepare()
