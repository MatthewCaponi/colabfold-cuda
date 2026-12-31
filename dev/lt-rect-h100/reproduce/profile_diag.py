"""Diagnostic CUPTI calls only. Never mix these with job timings."""
from final_bench import *
def profile(n,a):
    print(time.strftime("%T",time.gmtime()),n,a,flush=True)
    log=root/"diagnostics"/f"n{n}-{a}.log"
    exe=root/("gbr" if a=="B" else "stock")
    env={k:v for k,v in os.environ.items() if not k.startswith(("AF3_","LF_"))}
    env["AF3_TC16_LT_SAY"]="1"
    if a=="B":env["AF3_TC16_LT_RECT"]="1"
    if a=="C":env["AF3_TC16_LT_OFFGRID"]="2"
    inp=root/"inputs"/str(n)
    ref=json.loads((out/f"ref-dense16-{n}.json").read_text())
    with tempfile.TemporaryDirectory(dir="/dev/shm",prefix="orbit-diag-") as td:
        dirs=[Path(td)/str(i+1) for i in range(2)]
        for d in dirs:d.mkdir()
        args=[str(exe),",".join([str(inp)]*2),f"--bundle={root}/weights/af3am-openbind0","--family=openbind0",
              "--recycles=10","--samples=5","--steps=200","--seed=1","--approx=2","--no-fp8","--profile",
              "--out="+",".join(str(d/"fold.cif") for d in dirs)]
        start=time.time()
        with log.open("xb") as sink:
            subprocess.run(args,env=env,cwd=root/"src",timeout=180,check=True,stdout=sink,stderr=subprocess.STDOUT)
        txt=log.read_text()
        assert txt.count("GPU kernel time ")==2
        _,picks=validate(txt.replace("GPU kernel time ","PROFILE "),n,2,True)
        for d in dirs:
            assert {f.name for f in d.iterdir()}==names
            assert {s:digest(d/s) for s in names}==ref
        print("MATCH",digest(log),picks,flush=True)
for n in (889,1111,1163,648,681):
    for a in "ABC":profile(n,a)
print("COMPLETE profiles",flush=True)
