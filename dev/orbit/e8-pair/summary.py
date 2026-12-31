"""Summarize the balanced per-quartet timing observations from e8."""
import collections
import re
import statistics as st
import sys
from pathlib import Path

rows = collections.defaultdict(list)
passed = set()
lines = Path(sys.argv[1] if len(sys.argv) > 1 else "run.log").read_text().splitlines()
last = re.fullmatch(r"ALL_PASS cases=(\d+) rounds=(\d+) reps=(\d+)",lines[-1])
if not last:
    sys.exit("Missing ALL_PASS, refusing partial timing data.")
cases, rounds, reps = map(int,last.groups())
for line in lines:
    ok = re.fullmatch(r"PASS (\w+) pf=([01]) ord0=([01]) bytes=\d+ guards=both overflow=0",line)
    if ok:
        passed.add(ok.groups())
    if not line.startswith("TIME,"): continue
    _,name,subs,ns,pf,order,r,seq,n,*raw=line.split(",")
    group=rows[name,pf,order]
    if int(n)!=reps or int(r)!=len(group) or seq!=("BAAB" if len(group)%2 else "ABBA") or len(raw)!=4:
        sys.exit("Incomplete or unbalanced timing observations")
    times=list(map(float,raw))
    a,b=[st.mean(t for x,t in zip(seq,times) if x==arm) for arm in "AB"]
    group.append((a,b,100*(b/a-1)))
if len(passed)!=4*cases or len(rows)!=(7*4 if rounds else 0):
    sys.exit("Missing equivalence or timing groups")
print(f"PASS {cases} cases x 2 pfGate x 2 ORD0. T1=A, pair=B. Delta = 100*(B/A-1), negative is faster.")
if rows: print("case,pfGate,ORD0,quartets,median_A_us,median_B_us,median_delta_pct,mean_delta_pct,B_faster")
for key,obs in rows.items():
    if key not in passed or len(obs)!=rounds: sys.exit("Missing checks or timing quartets")
    a,b,d=zip(*obs)
    print(",".join(key)+f",{rounds},{st.median(a):.4f},{st.median(b):.4f},{st.median(d):+.3f},{st.mean(d):+.3f},{sum(x<0 for x in d)}")
