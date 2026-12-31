"""Single GPU, full warm benchmark. Keep timing, trace and control series distinct."""
from pathlib import Path
from statistics import mean
import hashlib,json,os,re,sys,subprocess,tempfile,time
root=Path(__file__).resolve().parent
out=root/"evidence"
row=re.compile(r'^fold 1: trunk (\d+\.\d+) ms \(11 passes\), diffusion (\d+\.\d+) ms \(200 steps x 5\), confidence (\d+\.\d+) ms, total (\d+\.\d+) ms$',re.M)
stages=("trunk","diffusion","confidence","total")
tile=re.compile(r'tc16 cuBLASLt (\d+): np (\d+) ld (\d+) -> plan tile (\d+)([^\n]*)')
names={s+e for s in ["fold"]+[f"fold_sample{i}" for i in range(5)]
       for e in (".cif","_summary_confidences.json","_confidences.json")}|{"fold_ranking_scores.csv"}
def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def validate(txt,n,k,trace,sparse=False):
    if re.search(r'pv-redo:|overflowed|non-finite|partial trace|CUPTI dropped|skipped timing|GPU kernel time |nan\b',txt,re.I): raise ValueError("Rejected fold log")
    rows=row.findall(txt)
    assert len(rows)==k==txt.count("fold 1: trunk")
    tag=" --spatt" if sparse else ""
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
    mode="spatt" if sparse else "dense"
    label=f"{mode}{bits}-{n}"
    run=f"{series}-{label}-{idx}-{arm}"
    log=out/f"{run}.log"
    print(time.strftime("%T",time.gmtime()),run,flush=True)
    assert not log.exists()
    inp=root/"inputs"/str(n)
    exe=root/("stock" if arm in "AC" else "gbr")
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
        args+=["--out="+",".join(str(d/"fold.cif") for d in dirs)]
        start=time.time()
        with log.open("xb") as sink:
            subprocess.run(args,env=env,cwd=root/"src",timeout=180,check=True,stdout=sink,stderr=subprocess.STDOUT)
        elapsed=time.time()-start
        calls,picks=validate(log.read_text(),n,k,trace,sparse)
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
        rec=dict(series=series,n=n,arm=arm,idx=idx,trace=trace,sparse=sparse,bits=bits,start=start,elapsed=elapsed,
            log=log.name,sha=digest(log),picks=picks,calls=calls,ref=digest(file),hashes=manifest,mismatch=mismatch)
        with (out/"runs.jsonl").open("a") as f:f.write(json.dumps(rec)+"\n")
        if any(mismatch):raise ValueError(f"Byte mismatch {mismatch}")
        if trace:print(picks,flush=True)
        return rec
def block(n,order,series,sparse=False,bits=16):
    rows=[trial(n,a,series,i,sparse=sparse,bits=bits) for i,a in enumerate(order)]
    for stage in ("total","trunk"):
        print("MEAN",series,n,stage,{a:round(mean(c[stage] for r in rows if r["arm"]==a for c in r["calls"][1:]),3) for a in sorted(set(order))},flush=True)
def main(group):
    out.mkdir(exist_ok=True)
    if group=="trace":
        for n,order in ((889,"ABCD"),(1111,"ABC"),(648,"ABC"),(1163,"ABC"),(1001,"AB"),(1371,"AB")):
            for i,a in enumerate(order):trial(n,a,group,i,trace=True)
    elif group=="primary":
        for n in (889,1111,648,1163):block(n,"ABCCBA",group)
        for n in (1163,648,1111,889):block(n,"CBAABC",group+"2")
    elif group=="transfer":
        for n,o in ((757,"ABBA"),(1011,"ABBA"),(1371,"ABBA"),(903,"ABBA")):block(n,o,group)
    elif group=="checks":
        for n,o in ((1065,"AB"),(1341,"AB"),(1001,"AB"),(1000,"AB"),(1400,"AB"),(889,"AD"),(1111,"AD")):block(n,o,group)
        block(889,"AB",group,bits=8)
        for n in (889,1111):block(n,"ABBA",group,sparse=True)
    else: raise ValueError(group)
    print("COMPLETE",group,flush=True)
if __name__=="__main__":
    for arg in sys.argv[1:]:main(arg)
