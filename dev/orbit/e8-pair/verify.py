"""Check captured outputs and recompute pooled paired medians without CUDA."""
import hashlib
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
raw = root/'raw'
def check(ok, why):
    if not ok:
        raise ValueError(why)

for row in (raw/'SHA256SUMS').read_text().splitlines():
    digest, name = row.split()
    check(hashlib.sha256((raw/name).read_bytes()).hexdigest()==digest, name)
groups = defaultdict(list)
for tag in ['run','0x63e8931d','0x12345']:
    log = raw/(tag+'.out.txt')
    report = subprocess.check_output([sys.executable, str(root/'summary.py'), str(log)], text=True)
    check(report==(raw/('summary.txt' if tag=='run' else tag+'.txt')).read_text(), tag)
    checks = set()
    for line in log.read_text().splitlines():
        if line.startswith('PASS '):
            _, case, pf, order, size, guard, ovf = line.split()
            check(guard=='guards=both' and ovf=='overflow=0',line)
            if case=='signed256':
                check(size=='bytes=10485760',line)
            checks.add((case,pf,order))
        if not line.startswith('TIME,'):
            continue
        _,case,subs,samples,pf,order,r,seq,n,*values = line.split(',')
        check(n=='48' and seq==('ABBA' if int(r)%2==0 else 'BAAB'),line)
        times = [float(t) for t in values]
        check(all(math.isfinite(t) and t>0 for t in times),line)
        outer = (times[0]+times[3])/2
        inner = (times[1]+times[2])/2
        a,b = (outer,inner) if seq=='ABBA' else (inner,outer)
        groups[(case,pf,order)].append((a,b,100*(b-a)/a))
    check(len(checks)==52,tag)
check(len(groups)==28,'grid')
print('case,pfGate,ORD0,A_us,B_us,delta_pct,B_wins,quartets')
for key,vals in sorted(groups.items()):
    check(len(vals)==32,str(key))
    a,b,d = zip(*vals)
    print(','.join(key)+f',{median(a):.4f},{median(b):.4f},{median(d):+.3f},{sum(x<0 for x in d)},{len(vals)}')
