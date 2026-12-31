"""Single GPU, full warm benchmark. Keep timing, trace and control series distinct."""
from pathlib import Path
from statistics import mean
import hashlib,json,os,re,sys,subprocess,tempfile,time
root=Path(__file__).resolve().parent
out=root/"narrow_runs"
row=re.compile(r'^fold 1: trunk (\d+\.\d+) ms \(11 passes\), diffusion (\d+\.\d+) ms \(200 steps x 5\), confidence (\d+\.\d+) ms, total (\d+\.\d+) ms$',re.M)
stages=("trunk","diffusion","confidence","total")
tile=re.compile(r'tc16 cuBLASLt (\d+): np (\d+) ld (\d+) -> plan tile (\d+)([^\n]*)')
names={s+e for s in ["fold"]+[f"fold_sample{i}" for i in range(5)]
       for e in (".cif","_summary_confidences.json","_confidences.json")}|{"fold_ranking_scores.csv"}
def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def validate(txt,n,k,trace,sparse=False,toma=False):
    if re.search(r'pv-redo:|overflowed|non-finite|partial trace|CUPTI dropped|skipped timing|GPU kernel time |nan\b',txt,re.I): raise ValueError("Rejected fold log")
    rows=row.findall(txt)
    assert len(rows)==k==txt.count("fold 1: trunk")
    tag=" --toma" if toma else " --spatt" if sparse else ""
    assert txt.count(f"; {n} tokens (--approx=2{tag})")==k
    assert txt.count(f"trunk: {n} tokens, 1024 MSA rows,")==k
    assert len(re.findall(r"seed 1 sample \d+: mean pLDDT",txt))==5*k
    picks=sorted(set(tile.findall(txt)))
    if trace:
        assert picks and all(v=="130300" for v,*_ in picks)
    else: assert not picks
    return [dict(zip(stages,map(float,r))) for r in rows],picks
def trial(n,arm,series,idx,*,trace=False,sparse=False,bits=16):
    k=1 if trace else 3
    toma=series=="toma"
    mode="toma" if toma else "spatt" if sparse else "dense"
    label=f"{mode}{bits}-{n}"
    run=f"{series}-{label}-{idx}-{arm}"
    log=out/f"{run}.log"
    print(time.strftime("%T",time.gmtime()),run,flush=True)
    assert not log.exists()
    inp=root/"inputs"/str(n)
    exe=root/("stock" if arm in "AC" else "tbr")
    env={key:v for key,v in os.environ.items() if not key.startswith(("AF3_","LF_"))}
    if arm=="B":env["AF3_TC16_LT_RECT"]="1"
    if arm=="C":env["AF3_TC16_LT_OFFGRID"]="2"
    if trace:env["AF3_TC16_LT_SAY"]="1"
    with tempfile.TemporaryDirectory(dir="/dev/shm",prefix="orbit-rect-") as td:
        tmp=Path(td)
        dirs=[tmp/str(i+1) for i in range(k)]
        for d in dirs:d.mkdir()
        args=[str(exe),",".join([str(inp)]*k),f"--bundle={root}/weights/af3am-openbind0","--family=openbind0",
              "--recycles=10","--samples=5","--steps=200","--seed=1","--approx=2"]
        if bits==16:args.append("--no-fp8")
        if sparse: args.append("--spatt")
        if toma:
            assert not sparse
            args.append("--toma")
            env.update(x.split("=",1) for x in "AF3_FL_SP_MODE=0 AF3_TOK_SP=0 AF3_ATOM_TOMA=0 AF3_TOMA_NA_GUARD=1 AF3_TOMA_STAGGER=1 AF3_TOMA_ANCHOR_PCT=20 AF3_TOMA_COCC=1 AF3_TOMA_COCC_KEEP=0.25 AF3_COCC_SPAN=1 AF3_TOMA_SHORT_MAX=80 AF3_TOMA_NA_SIGMA=10000 AF3_TOMA_SIGMA=128 AF3_TOMA_GROUP=4 AF3_TOMA_SIGMA2=32 AF3_TOMA_GROUP2=2".split())
        args+=["--out="+",".join(str(d/"fold.cif") for d in dirs)]
        start=time.time()
        with log.open("xb") as sink:
            subprocess.run(args,env=env,cwd=root/"src",timeout=180,check=True,stdout=sink,stderr=subprocess.STDOUT)
        elapsed=time.time()-start
        calls,picks=validate(log.read_text(),n,k,trace,sparse,toma)
        manifest=[]
        for d in dirs:
            assert {f.name for f in d.iterdir()}==names
            files={s:digest(d/s) for s in sorted(names) if (d/s).stat().st_size}
            assert files.keys()==names
            manifest.append(files)
        file=out/f"ref-{label}.json"
        if not file.exists():
            assert arm=="A"
            file.write_text(json.dumps(manifest[0],sort_keys=True,indent=1))
        ref=json.loads(file.read_text())
        mismatch=[[s for s in sorted(names) if files[s]!=ref[s]] for files in manifest]
        rec=dict(series=series,n=n,arm=arm,idx=idx,trace=trace,sparse=sparse,toma=toma,bits=bits,start=start,elapsed=elapsed,
            log=log.name,sha=digest(log),picks=picks,calls=calls,ref=digest(file),hashes=manifest,mismatch=mismatch)
        with (out/"runs.jsonl").open("a") as f:f.write(json.dumps(rec)+"\n")
        if any(mismatch):raise ValueError(f"Byte mismatch {mismatch}")
        if trace:print(picks,flush=True)
        return rec
def block(n,order,series,sparse=False,bits=16):
    rows=[trial(n,a,series,i,sparse=sparse,bits=bits) for i,a in enumerate(order)]
    for stage in ("total","trunk"):
        print("MEAN",series,n,stage,{a:round(mean(c[stage] for r in rows if r["arm"]==a for c in r["calls"][1:]),3) for a in sorted(set(order))},flush=True)


if __name__=="__main__":
    out.mkdir()
    for n in (655,680,893,1001,1065,1111,1163,1341,1371):
        expected={655:"197",680:"201",893:"165"}.get(n)
        for i,a in enumerate("ABCD" if expected else "AB"):
            r=trial(n,a,"trace",i,trace=True)
            taken=[p[3] for p in r["picks"] if 'compact' in p[4]]
            assert taken==([expected] if expected and a=='B' else [])
    print("COMPLETE trace",flush=True)
    for n in (893,655,680):block(n,"ABCCBA","primary")
    for n in (680,655,893):block(n,"CBAABC","primary2")
    print("COMPLETE primary",flush=True)
    for n in (655,680,893):block(n,"DBBD","binary")
    for n in (893,680,655):block(n,"BDDB","binary2")
    print("COMPLETE binary",flush=True)
    block(893,"AB","checks",bits=8)
    for n in (893,655,680):block(n,"ABBA","spatt",sparse=True)
    for n in (680,655,893):block(n,"ABBA","toma")
    print("COMPLETE narrow",flush=True)
