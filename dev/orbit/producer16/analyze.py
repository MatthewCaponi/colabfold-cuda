"""Summarize paired blocks. A positive percentage means slower than stock."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, median,quantiles
from hashlib import sha256
import csv
import sys
base=Path(__file__).resolve().parent
out=[]
for folder,names in [('evidence',('serial','overlap')),('prefetch',('prePair','preProd'))]:
    f=base/folder
    if not f.exists():continue
    assert (f/'done').exists()
    assert 'verified' in (f/'log').read_text()
    data=defaultdict(list)
    for seed in ['quick','1442','1443']:
        log=(f/(seed+'.log')).read_text()
        for k in [0,1,2]:
            assert log.count(f"arm={k} delta pair 0 row QKVB 0 0 0 0 col QKVB 0 0 0 0 ovf 0")== (6 if k else 12)
            assert log.count(f"BT=1 arm={k} diff 0 NaN 0 nonzero ")==(2 if k else 4)
        if seed=='quick':continue
        with (f/(seed+'.csv')).open() as fp:
            for x in csv.DictReader(fp):
                assert x['seed']==seed and x['calls']=='8'
                n,m,r,j,k=map(int,[x[z] for z in ('n','pm','round','order','arm')])
                t,u=float(x['producer_us']),float(x['reader_us'])
                assert t>0 and (u>0 if n==1000 else u==0)
                data[n,m,seed,r].append((j,k,t,u))
    assert len(data)==144
    for n in (800,1000,1200):
        for m in (2,3,'both'):
            groups=[v for (nn,mm,s,r),v in data.items() if n==nn and m in (mm,'both')]
            assert len(groups)==(48 if m=='both' else 24)
            for v in groups:
                assert [x[0] for x in v]==list(range(6))
                assert sorted(x[1] for x in v[:3])==[0,1,2]
                assert [x[1] for x in v[:3]]==[x[1] for x in v[:2:-1]]
            for j,kind in enumerate(names,1):
                for metric in (['producer','reader','sum'] if n==1000 else ['producer']):
                    def calc(v,k):
                        return mean((t if metric=='producer' else u if metric=='reader' else t+u) for _,a,t,u in v if a==k)
                    a=[calc(v,0) for v in groups]
                    b=[calc(v,j) for v in groups]
                    d=[y-x for x,y in zip(a,b)]
                    p=[100*(y/x-1) for x,y in zip(a,b)]
                    lo,mid,hi=quantiles(p,n=4,method='inclusive')
                    row=[n,m,kind,metric,len(p),*[round(x,4) for x in [median(a),median(b),median(d),mid,lo,hi]],sum(x<0 for x in d)]
                    out.append(row)
                    if m=='both' and metric=='producer':print(*row)
with (base/'summary.csv').open('w',newline='') as fp:
    w=csv.writer(fp,lineterminator='\n')
    w.writerow('n pm mode metric blocks stock_us candidate_us delta_us delta_pct q25 q75 faster'.split())
    w.writerows(out)
