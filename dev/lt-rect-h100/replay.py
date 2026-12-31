"""Read the public table and recompute reductions from calls 2 and 3."""
import csv,sys,statistics as st
from pathlib import Path
from collections import defaultdict

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def replay(folder):
    groups=defaultdict(list)
    refs={}
    num=0
    procs=defaultdict(list)
    for r in read(folder/'calls.csv'):
        k=(r['tokens'],r['bits'],r['sparse'],r['toma'])
        h=r['manifest_sha256']
        assert refs.setdefault(k,h)==h and len(h)==64
        procs[int(r['process'])].append(r)
        num+=1
    assert list(procs)==list(range(1,len(procs)+1))
    for proc,rs in procs.items():
        first=rs[0]
        trace=int(first['traced'])
        assert list(map(lambda x:int(x['call']),rs))==([1] if trace else [1,2,3])
        assert all(all(r[k]==first[k] for k in ('series','tokens','bits','sparse','toma','arm','traced','tiles','manifest_sha256')) for r in rs)
        if trace:
            assert first['tiles']
            continue
        assert not first['tiles']
        series={'primary2':'primary','binary2':'binary','fifth2':'fifth'}.get(first['series'],first['series'])
        key=(series,first['tokens'],first['bits'],first['sparse'],first['toma'])
        groups[key].append(rs[1:])
    distinct={}
    same={}
    for summary in read(folder/'summary.csv'):
        key=tuple(summary[k] for k in ('series','tokens','bits','sparse','toma'))
        group=groups.pop(key)
        order=''.join(rs[0]['arm'] for rs in group)
        assert summary['order']==order
        def avg(arm,stage,i=None):
            rows=[rs for rs in group if rs[0]['arm']==arm]
            assert len(rows)*2==int(summary['warm_per_arm'])
            return st.mean(float(r[stage]) for rs in rows for j,r in enumerate(rs) if i is None or j==i)
        def check(k,v):assert abs(v-float(summary[k]))<0.000051,(key,k,v,summary[k])
        def reduction(a,i=None):return 100*(1-avg('B','total',i)/avg(a,'total',i))
        for a in set(order):
            for stage in ('total','trunk'):check(a+'_'+stage+'_ms',avg(a,stage))
            if 'B' in order and a!='B':check('reduction_vs_'+a+'_pct',reduction(a))
        if 'B' in order:
            for i in range(2):check(f'call{i+2}_pct',reduction('A' if 'A' in order else 'D',i))
        if key[0] in ['primary','fifth']:
            assert order=='ABCCBACBAABC'
            distinct[int(key[1])]=tuple(avg(a,'total') for a in 'ABC')
        if key[0]=='binary':
            assert order=='DBBDBDDB'
            same[int(key[1])]=tuple(avg(a,'total') for a in 'DB')
    assert not groups and distinct.keys()==same.keys()
    print(folder.name,len(procs),"processes",num,"calls",len(refs),"manifests")
    if distinct:
        assert sorted(distinct) in ([648,681,889,1111,1163],[655,680,893])
        def report(x,y):return f'{100*(1-x/y):+.3f}%'
        print('n   C378 ms   on ms   OFFGRID=2 ms   vs C378   vs forced   vs unset (same binary)')
        for n,(a,b,c) in sorted(distinct.items()):
            d,e=same[n]
            print(n,round(a,3),round(b,3),round(c,3),report(b,a),report(b,c),report(e,d))
        a,b,c=map(sum,zip(*distinct.values()))
        d,e=map(sum,zip(*same.values()))
        print("Reduction in sum of the mean times",report(b,a),report(b,c),report(e,d))

if __name__=='__main__':
    for d in sys.argv[1:]: replay(Path(d))
