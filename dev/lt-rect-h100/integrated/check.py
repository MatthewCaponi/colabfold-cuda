"""Replay the integrated switch checks with Python 3.11+. No GPU needed."""
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "reproduce"))
import verify

def read(name):
    with (here / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))

def check_pair():
    results = verify.audit(here / "events.csv", 37911, 32)
    assert [{k:str(r.get(k, "")) for k in results[2]} for r in results] == read("synthetic.csv")
    with (here / "events.csv").open() as f:
        for r in csv.reader(f):
            if r[0] == "TIME":
                assert 0 < float(r[-1]) < math.inf
    prior = read("../review/summary.csv")
    assert len(results) == len(prior) == 52
    changed = {}
    for r, old in zip(results, prior):
        assert all(str(r[k]) == old[k] for k in ("m", "ld", "base", "rect"))
        if r["base"] != r["rect"]:
            a, b = r["base"].split("/"), r["rect"].split("/")
            assert not int(b[3]) & 4
            changed[r["m"]] = (int(a[1]), int(b[1]))
    assert changed == {656:(251,197), 688:(255,201), 896:(248,165)}
    guards = read("guards.csv")
    expected = ["unset", "RECT=0", "OFFGRID=0", "OFFGRID=2", "TILE=0", "PLAIN=0"]
    assert len(guards) == len(expected) * 52
    for i, row in enumerate(guards):
        r = results[i % 52]
        case = expected[i // 52]
        assert row["case"] == case and row["base"] == row["integrated"]
        assert int(row["m"]) == r["m"] and int(row["ld"]) == r["ld"]
        if case in expected[:2]:
            assert row["base"] == r["base"]
    print("52 plan pairs reproduced, 104 exact comparisons, 312 guard pairs matched")
    print("Isolated timing blocks won", sum(r.get("wins",0) for r in results), "/ 96")

def check_jobs():
    calls = read("calls.csv")
    assert len(calls) == 95
    traces, timed = calls[:23], calls[23:]
    selection = {655:("251","197+|251"), 680:("255","201+|255"), 896:("20|248","165+|20")}
    lengths = [*selection, *range(200, 1401, 200)]
    ordered = {}
    for r in read("plans.csv"):
        assert r["version"]=="130300"
        key = (int(r["tokens"]),r["arm"])
        ordered.setdefault(key,[]).append((r["m"],r["ld"],r["tile"],r["label"]))
    for r in traces:
        steps = ordered.get((int(r["tokens"]), r["arm"]), [])
        assert r["tiles"]=="|".join(t+("+" if "compact" in label else "") for m,ld,t,label in sorted(set(steps)))
    assert [(int(r["tokens"]),r["arm"]) for r in traces] == [
        (n,a) for n in lengths for a in ("ABC" if n in selection else "AB")]
    for n in lengths:
        rows = [r for r in calls if int(r["tokens"]) == n]
        plans = [r["tiles"] for r in rows if r["traced"] == "1"]
        if n in selection:
            x,y = selection[n]
            assert plans == [x,y,x]
            assert ordered[n,"A"] == ordered[n,"C"]
            assert len(ordered[n,"A"]) == len(ordered[n,"B"]) == 2
            assert sum(a != b for a,b in zip(ordered[n,"A"], ordered[n,"B"])) == 1
        else:
            assert plans[0] == plans[1] and "+" not in plans[0]
            assert ordered.get((n,"A")) == ordered.get((n,"B"))
            assert bool(plans[0]) == (n>400)
        files = {r["file"]:r["sha256"] for r in read("outputs.csv") if int(r["tokens"]) == n}
        assert len(files) == 19
        manifest = json.dumps(files, sort_keys=True, indent=1).encode()
        assert {r["manifest_sha256"] for r in rows} == {hashlib.sha256(manifest).hexdigest()}
    assert all(r["series"]=="trace" and r["traced"]=="1" and r["call"]=="1" for r in traces)
    assert all(r["bits"]=="16" and r["sparse"]==r["toma"]=="0" for r in calls)
    assert all(r["traced"]=="0" and not r["tiles"] for r in timed)
    assert [(r["series"], int(r["tokens"]), r["arm"], int(r["call"])) for r in timed] == [
        (series,n,a,i) for series,ns,order in
        [("primary",[896,680,655],"ABBA"),("primary2",[655,680,896],"BAAB")]
        for n in ns for a in order for i in (1,2,3)]
    for row in read("summary.csv"):
        n = int(row["tokens"])
        data = [r for r in timed if int(r["tokens"]) == n and r["call"]!="1"]
        assert len(data)==16
        for start in range(0,len(data),4):
            pair=data[start:start+4]
            for stage in ("total","trunk"):
                totals={a:sum(float(r[stage]) for r in pair if r["arm"]==a) for a in "AB"}
                assert totals["B"] < totals["A"]
        means = {}
        for a in "AB":
            for stage in ["total", "trunk"]:
                times = [float(r[stage]) for r in data if r["arm"]==a]
                assert len(times)==8 and all(0<t<math.inf for t in times)
                means[a,stage] = statistics.mean(times)
                assert round(means[a,stage],4) == float(row[f"{a}_{stage}_ms"])
        x,y = means["A","total"],means["B","total"]
        assert round(100*(1-y/x),4) == float(row["reduction_vs_A_pct"])
        print(n, "warm total ms", round(x,3), "->", round(y,3), "reduction %", row["reduction_vs_A_pct"])
    assert sorted(int(r["tokens"]) for r in read("summary.csv")) == sorted(selection)
    print("All 95 call records match the 10 reference manifests. All seven scored plan sets unchanged.")

if __name__ == "__main__":
    check_pair()
    check_jobs()
