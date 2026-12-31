"""Offline checks of the synthetic dense attention H100 V-layout experiment."""
import csv, hashlib, statistics as st, re
from collections import defaultdict
from pathlib import Path
E=Path("evidence")
assert (E/"done").exists() and not (E/"fail").exists()
for line in (E/"SHA256SUMS").read_text().splitlines():
    h,f=line.split()
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
target=set((n,b) for n in range(400,1401,200) for b in range(2))
print("negative control differing bytes")
for label in ("quick","1222","1223"):
    txt=(E/(label+".log")).read_text()
    assert len(re.findall(r"^check (?:stock|strip) bytes=\d+ nan=0 different=0 nonzero=[1-9]\d* overflow=0 guards=ok$",txt,re.M))==24
    assert {(int(n),int(b)) for n,b in re.findall(r"^n=(\d+) bt=(\d)",txt,re.M)}==target
    broken=re.findall(r"^check broken bytes=128000000 nan=0 different=(\d+) nonzero=\d+ overflow=0 guards=ok$",txt,re.M)
    assert len(broken)==1 and int(broken[0])>0
    print(label,broken[0])
sass=defaultdict(dict)
for row in csv.DictReader((E/"sass.csv").open()):
    if row['mode']=="brokenK":continue
    key=row['last'],row['expf'],row['bt']
    sass[key][row['mode']]=tuple(int(row[x]) for x in ('qgmma','bar_sync','depbar','arrive','ldl','stl'))
assert len(sass)==12 and all(s['stripK']==s['streamRows8_4x4K'] and s['stripK'][1]==1 and s['stripK'][-2:]==(0,0) for s in sass.values())
assert (E/"build.log").read_text().count("Used 96 registers, used 1 barriers")==25
raw=defaultdict(list)
for seed in (1222,1223):
    with (E/f"{seed}.csv").open() as f:
        for r in csv.DictReader(f):
            key=(int(r['n']),int(r['bt']),seed,int(r['round']))
            assert int(r['order'])==len(raw[key])
            raw[key].append((r['mode'],float(r['us'])))
assert set(raw)=={(n,b,s,r) for n,b in target for s in (1222,1223) for r in range(12)}
groups=defaultdict(list)
for (n,b,s,r),q in sorted(raw.items()):
    assert [x[0] for x in q]==(["stock","strip","strip","stock"] if not r%2 else ["strip","stock","stock","strip"])
    a,d=[st.mean(t for k,t in q if k==mode) for mode in ("stock","strip")]
    for key in ((n,b),(n,"both"),("all","both"),("all",s)):
        groups[key].append((a,d,100*(d/a-1)))
print("microseconds, paired quartets. Negative means strip is faster.")
with Path("summary.csv").open("w",newline="") as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['n','bt_or_seed','quartets','stock_us_median','strip_us_median','paired_pct_median','p25_pct','p75_pct','strip_wins'])
    for k in [*sorted(target),*((n,"both") for n in range(400,1401,200)),("all","both"),("all",1222),("all",1223)]:
        a,b,d=zip(*groups[k])
        q1,mid,q3=st.quantiles(d,n=4,method="inclusive")
        row=[*k,len(a),*(f"{t:.4f}" for t in (st.median(a),st.median(b),mid,q1,q3)),sum(x<0 for x in d)]
        print(*row)
        w.writerow(row)
