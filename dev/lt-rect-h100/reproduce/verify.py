"""Verify retained synthetic evidence. The shape, rather than an individual event, is the unit."""
import csv, math, statistics, sys
from collections import defaultdict
from pathlib import Path
def audit(csvfile,seed=7218,rounds=56):
    plans={}
    checks=set()
    times=defaultdict(lambda:defaultdict(list))
    for row in csv.reader(Path(csvfile).open()):
        kind,n,*args=row
        n=int(n)
        if kind=='PLAN':
            ld,a,b=args
            assert n not in plans and int(ld)==(n+63)//64*64
            plans[n]=(a,b)
        elif kind=='CHECK':
            trial_seed,error=map(int,args)
            assert error==0 and (n,trial_seed) not in checks
            checks.add((n,trial_seed))
        elif kind=='TIME':
            r,pos,j=map(int,args[:3])
            assert j==int((pos in (1,2))^(r%2==1))
            assert pos==len(times[n][r])
            times[n][r].append((j,float(args[-1])))
        else:raise ValueError(row)
    assert list(plans)==list(range(624,1441,16))
    assert checks=={(n,v) for n in plans for v in (seed,seed+37911)}
    changed=[m for m,(a,b) in plans.items() if a!=b]
    assert list(times)==changed and not set(changed).intersection([624,800,1008,1200,1408,1424,1440])
    results=[]
    for n,(a,b) in plans.items():
        res=dict(m=n,ld=(n+63)//64*64,base=a,rect=b)
        if n in times:
            assert sorted(times[n])==list(range(rounds))
            def avg(t,j):return statistics.mean(ti for v,ti in t if v==j)
            pairs=[]
            for block in times[n].values():
                assert len(block)==4
                pairs.append([avg(block,j) for j in range(2)])
            pct=[100*(1-y/x) for x,y in pairs]
            x,y=[statistics.mean(p[j] for p in pairs) for j in range(2)]
            res.update(base_us=round(x,4),rect_us=round(y,4),reduction=round(100*(1-y/x),3),
                       median=round(statistics.median(pct),3),wins=sum(v>0 for v in pct),blocks=len(pct))
        results.append(res)
    return results
if __name__=="__main__":
    r=audit(sys.argv[1],*map(int,sys.argv[3:]))
    changed=[x for x in r if 'base_us' in x]
    print("Shapes",len(r),"changed",len(changed),"mean positive",sum(x['reduction']>0 for x in changed),"median",statistics.median(x['reduction'] for x in changed),"wins",sum(x['wins'] for x in changed))
    for x in changed:
        if x['reduction']<5 or x['m'] in [656,688,896,1120,1168,1376]: print(x['m'],x['base'],x['rect'],x['reduction'],x['median'],x['wins'])
    with open(sys.argv[2],"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=changed[0].keys());w.writeheader();w.writerows(r)
