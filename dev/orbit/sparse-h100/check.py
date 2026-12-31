"""Recompute the paired table from the individual cold and warm fold times."""
import csv
from math import expm1, log
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parent
calls = list(csv.DictReader((root/"calls.csv").read_text().splitlines()))
quartets = list(csv.DictReader((root/"timings.csv").read_text().splitlines()))
assert len(calls) == 540 and len(quartets) == 40
assert len(set((r["series"], r["tokens"], r["quartet"], r["position"], r["call"]) for r in calls)) == 540
assert len(set((r["series"], r["tokens"], r["block"]) for r in quartets)) == 40
pairs = {}
for q in quartets:
    n, s, i = int(q["tokens"]), q["series"], q["block"]
    rows = [r for r in calls if r["series"] == s and int(r["tokens"]) == n and r["quartet"] == i]
    assert len(rows) == 12 and all(r["diagnostic"] == "0" for r in rows)
    assert q["order"] == ("ABBA" if int(i) % 2 else "BAAB")
    arms = [q["baseline"],q["candidate"]]
    assert arms == (["1","2"] if s=="control" else ["0","2"])
    assert all(r["plan"] == arms["AB".index(q["order"][int(r["position"])-1])] for r in rows)
    warm = [r for r in rows if r["call"] in ("2","3")]
    for stage in ("trunk","diffusion","confidence","total"):
        key = stage + "_ms"
        a,b = [mean(float(r[key]) for r in warm if r["plan"] == arm) for arm in arms]
        assert abs(a - float(q["baseline_"+key])) < 1e-5
        assert abs(b - float(q["candidate_"+key])) < 1e-5
        assert abs(a - b - float(q["saved_"+key])) < 1e-5
    pairs.setdefault(n,[]).append((s, log(a/b), a-b, float(q["saved_trunk_ms"])))

print("tokens  median_ms  median_gain  total_wins  trunk_wins  extra_ms_vs_1")
log_total = log_repeat = 0.0
for n, tests in sorted(pairs.items()):
    v = [t for t in tests if t[0] != "control"]
    control = [t[2] for t in tests if t[0] == "control"]
    repeat = [t[1] for t in tests if t[0] == "repeat"]
    assert len(v)==6 and len(control)==len(repeat)==2
    typical = median(t[1] for t in v)
    log_total += typical
    log_repeat += median(repeat)
    print(f"{n:6} {median(t[2] for t in v):10.3f} {100*expm1(typical):10.4f}% "
          f"{sum(t[2]>0 for t in v):9}/6 {sum(t[3]>0 for t in v):9}/6 {mean(control):14.3f}")
print("Seven-length scenario assuming parity at 200/400")
print(f"Pooled medians {100*expm1(log_total/7):.4f}%, repeat medians {100*expm1(log_repeat/7):.4f}%")
