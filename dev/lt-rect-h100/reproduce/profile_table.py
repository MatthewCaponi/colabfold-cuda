"""Recheck hash, CUPTI diagnostics, folds and top-40 kernel rows."""
from pathlib import Path
import sys,re,csv
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p/'result' if (p/'result'/'final_bench.py').exists() else p))
import final_bench as br
def main(folder,table):
    names=[(n,a) for n in (889,1111,1163,648,681) for a in "ABC"]
    complete=(folder/"diag.log").read_text()
    assert "COMPLETE profiles" in complete
    checks=re.findall(r"^MATCH ([a-z0-9]{64}) ",complete,re.M)
    assert len(checks)==len(names)==len(list((folder/'diagnostics').glob('*.log')))
    data=[]
    for (n,a),sha in zip(names,checks):
        f=folder/'diagnostics'/f'n{n}-{a}.log'
        assert br.digest(f)==sha
        txt=f.read_text()
        calls,picks=br.validate(txt.replace('GPU kernel time ','PROFILE '),n,2,True)
        blocks=txt.split("GPU kernel time ")[1:]
        assert len(blocks)==2
        for i,b in enumerate(blocks,1):
            rows=re.findall(r"^ +([\d.]+) ms\s+[\d.]+%\s+(\d+)  (.+)$",b,re.M)
            assert len(rows)==40
            relevant=[(float(t),int(k),name) for t,k,name in rows if name.startswith("nvjet_sm90_tst_")]
            large=[r for r in relevant if r[1]>=1184]
            assert len(large)==1,(n,a,relevant)
            assert large[0][1] in (1184,1228)
            rowtime=sum(v for v,k,name in relevant)
            rowk=sum(k for v,k,name in relevant)
            data.append(dict(tokens=n,arm=a,call=i,main_name=large[0][-1],main_count=large[0][1],
                main_inclusive_ms=large[0][0],tst_top40_count=rowk,tst_top40_inclusive_ms=round(rowtime,2),
                profiled_trunk_ms=calls[i-1]['trunk'],profiled_total_ms=calls[i-1]['total']))
            if i==2:print(n,a,rowk,round(rowtime,2),large[0][-1][15:29],calls[i-1]['trunk'])
    with open(table,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
if __name__=='__main__': main(Path(sys.argv[1]),sys.argv[2])
