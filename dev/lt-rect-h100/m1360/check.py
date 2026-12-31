"""Replay request order, zero-workspace eligibility and the plan log."""
from pathlib import Path
import csv, re
root=Path(__file__).resolve().parent
rows=list(csv.DictReader((root/'plans.csv').open()))
logs=(root/'run.log').read_text()
assert logs.endswith("PASS\n")
picks=re.findall(r'tc16 cuBLASLt (\d+): np 1360 ld 1408 -> plan tile (\d+)',logs)
assert len(rows)==156 and len(picks)==12
for version in ("130101","130300"):
    for mode in ("default","0","2"):
        for channels in ("128","64"):
            use201=mode=="2" or (mode=="default" and version=="130101")
            def take():
                r=rows.pop(0)
                assert r["header"]==r["runtime"]==version and r["C"]==channels and r["offgrid"]==mode
                assert r["workspace"]=="0" and r["algorithm"]=="66" and r["splitK"]=="1"
                return r
            for q,size in enumerate([16,8] if use201 else [8],1):
                candidates=[]
                for i in range(8):
                    r=take()
                    assert list(map(int,(r['request'],r['want'],r['got'],r['ordinal'])))==[q,size,8,i+1]
                    candidates.append(int(r['tile']))
                assert candidates==[236,419,421,227,416,201,409,30]
            r=take()
            assert r["want"]==r["got"]==r["ordinal"]=="0"
            assert r["tile"]==("201" if use201 else "236")
            assert picks.pop(0)==(version,r["tile"])
assert not rows and not picks
print("PASS: 18 ordered lists, 144 candidates, 12 production choices")
