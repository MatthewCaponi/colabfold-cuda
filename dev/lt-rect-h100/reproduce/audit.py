"""Re-parse the logs and validate per-call hashes, then make shareable timing tables."""
from pathlib import Path
import csv,json,re,statistics as st,sys
from collections import defaultdict
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'result' if (here/'result'/'extra_bench.py').is_file() else here))
from extra_bench import digest,validate,names

def verify(folder):
    folder=Path(folder)
    logs=set()
    records=[]
    refs={}
    for line in (folder/'runs.jsonl').read_text().splitlines():
        r=json.loads(line)
        f=folder/r['log']
        assert f.parent==folder and f not in logs and digest(f)==r['sha']
        logs.add(f)
        assert r['arm'] in list('ABCD')
        assert r.get('toma',False)==(r['series']=='toma')
        key=('toma' if r.get('toma') else 'spatt' if r['sparse'] else 'dense')+str(r['bits'])+'-'+str(r['n'])
        ref=folder/('ref-'+key+'.json')
        if key not in refs:
            assert r['arm']=='A'
            refs[key]=r['ref']
        assert refs[key]==digest(ref)==r['ref']
        base=json.loads(ref.read_text())
        assert base.keys()==names and all(len(h)==64 for h in base.values())
        k=1 if r['trace'] else 3
        assert r['hashes']==[base]*k and r['mismatch']==[[]]*k
        log=f.read_text()
        assert log.count("trunk: the 1024 MSA rows drawn from 1025 afresh each pass")==k
        assert re.findall(r"seed 1 sample (\d+): mean pLDDT",log)==list("01234")*k
        assert len(re.findall(r"best: seed 1 sample [0-4]\b",log))==k
        calls,picks=validate(log,r['n'],k,r['trace'],r['sparse'],r.get('toma',False))
        assert calls==r['calls'] and [list(p) for p in picks]==r['picks']
        assert r["elapsed"]>sum(c["total"] for c in calls)*0.001
        if records:assert r["start"]>=records[-1]["start"]+records[-1]["elapsed"]
        records.append(r)
    return records

def check_orders(records,kind):
    expected={}
    def add(group,ns,order,bits=16,sp=False):
        for n in ns:expected[(group,n,bits,sp)]=order
    if kind=='pilot':
        add('smoke',[889,1111,1341,1065],"ABC")
        add('test',[893,1107],"ABCCBA")
        add('v1loss',[1065,1341],"ABBA")
    elif kind=='fresh_runs':
        add('trace',[678,654,687,882],"AB")
        add('draw',[654,687,882],"ABBA")
        add('panel',[678],"ABBA")
        for r in records:
            if r['trace']:
                target={654:'197',687:'201',882:'165',678:'201'}[r['n']]
                actual=[p[3] for p in r['picks'] if 'compact' in p[4]]
                assert actual==([target] if r['arm']=='B' else [])
    elif kind=='narrow_runs':
        target=[655,680,893]
        add("trace",target,"ABCD")
        add("trace",[1001,1065,1111,1163,1341,1371],"AB")
        add("primary",target,"ABCCBA")
        add("primary2",target,"CBAABC")
        add("binary",target,"DBBD")
        add("binary2",target,"BDDB")
        add("checks",[893],"AB",8)
        add("spatt",target,"ABBA",16,True)
        add("toma",target,"ABBA")
        for r in records:
            if r['trace']:
                target={655:'197',680:'201',893:'165'}.get(r['n'])
                actual=[p[3] for p in r['picks'] if 'compact' in p[4]]
                assert actual==([target] if r['arm']=='B' and target else [])
    else:
        add("trace",[889],"ABCD")
        add("trace",[1111,648,1163],"ABC")
        add("trace",[1001,1371],"AB")
        add("primary",[889,1111,648,1163],"ABCCBA")
        add("primary2",[889,1111,648,1163],"CBAABC")
        add("transfer",[757,1011,1371,903],"ABBA")
        add("checks",[1065,1341,1001,1000,1400],"AB")
        add("checks",[889,1111],"AD")
        add("checks",[889],"AB",8)
        add("checks",[889,1111],"ABBA",16,True)
        if kind=='evidence':
            add("trace5",[681],"ABC")
            add("fifth",[681],"ABCCBA")
            add("fifth2",[681],"CBAABC")
            add("binary",[648,681,889,1111,1163],"DBBD")
            add("binary2",[648,681,889,1111,1163],"BDDB")
            add("toma",[889,1111],"ABBA")
    orders=defaultdict(str)
    for r in records:
        k=(r['series'],r['n'],r['bits'],r['sparse'])
        assert r['idx']==len(orders[k])
        orders[k]+=r['arm']
        assert r['trace']==(r['series'] in ('trace','trace5','smoke'))
    assert expected==orders,[(k,expected.get(k),orders.get(k)) for k in set(expected)|set(orders) if expected.get(k)!=orders.get(k)]

def table(records):
    cells=defaultdict(list)
    for seq,r in enumerate(records):
        if not r['trace']:
            name={'primary2':'primary','fifth2':'fifth','binary2':'binary'}.get(r['series'],r['series'])
            cells[name,r['bits'],r['sparse'],r['n']].append(r)
    for (group,bits,sparse,n),runs in cells.items():
        arms=sorted(set(r['arm'] for r in runs))
        for arm in arms:
            assert all(sum(r['arm']==a for r in runs)==sum(r['arm']==arm for r in runs) for a in arms)
        def values(s,a,indices=(1,2)):
            return [r['calls'][i][s] for r in runs if r['arm']==a for i in indices]
        def avg(a,s='total'):return st.mean(values(s,a))
        def fmt(x):return round(x,4)
        def pct(x,y):return fmt(100*(1-x/y))
        ref='A' if 'A' in arms else 'D'
        record=dict(series=group,bits=bits,sparse=int(sparse),toma=int(group=='toma'),tokens=n,order=''.join(r['arm'] for r in runs),warm_per_arm=len(values('total',ref)))
        for arm in 'ABCD':
            for stage in ('total','trunk'):
                record[arm+'_'+stage+'_ms']=fmt(avg(arm,stage)) if arm in arms else ''
        for a in ('A','C','D'):
            record['reduction_vs_'+a+'_pct']=pct(avg('B'),avg(a)) if a in arms and 'B' in arms else ''
        for i in (1,2):
            record[f'call{i+1}_pct']=pct(st.mean(values('total','B',[i])),st.mean(values('total',ref,[i]))) if 'B' in arms else ''
        yield record
def save(records,dest):
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    def write(name,rows):
        with (dest/name).open("w",newline='',encoding="utf8") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    raw=[]
    for i,r in enumerate(records):
        for j,c in enumerate(r['calls']):
            raw.append(dict(process=i+1,series=r['series'],tokens=r['n'],bits=r['bits'],sparse=int(r['sparse']),toma=int(r.get('toma',False)),arm=r['arm'],
                            traced=int(r['trace']),tiles='|'.join(x[3]+('+' if 'compact' in x[-1] else '') for x in r['picks']),
                            call=j+1,**c,manifest_sha256=r['ref']))
    write('calls.csv',raw)
    write('summary.csv',list(table(records)))

if __name__=="__main__":
    folder=Path(sys.argv[1])
    rows=verify(folder)
    check_orders(rows,folder.name)
    save(rows,sys.argv[2])
    print(len(rows),'processes',sum(len(r['calls']) for r in rows),'calls',sum(len(r['calls'])*19 for r in rows),'files')
    for row in table(rows):
        print(*(str(row[k]) or '-' for k in ["series","bits","sparse","tokens","order","A_total_ms","B_total_ms","C_total_ms","D_total_ms","reduction_vs_A_pct","reduction_vs_C_pct","reduction_vs_D_pct"]))
