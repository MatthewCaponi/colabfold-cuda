"""Recompute paired statistics from h100.csv or a fresh run."""
import csv
from pathlib import Path
from statistics import median
import sys

groups = {}
path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("h100.csv")
with path.open(newline="") as fp:
    for row in csv.DictReader(fp):
        group = (row["mode"], int(row["n"]), int(row["S"]))
        ab = groups.setdefault(group, [])
        assert int(row["pair"]) == len(ab)
        ab.append((float(row["stock_us"]), float(row["joint_us"])))

assert len(groups) == 13
print("mode n S stock_us joint_us saved_us saved_pct wins pairs")
for (mode, n, rows), ab in groups.items():
    assert len(ab) == (16 if mode == "separated" else 24 if rows == 1024 else 12)
    assert all(a > 0 and b > 0 for a, b in ab)
    a0, b0 = map(median, zip(*ab))
    saved = median(a - b for a, b in ab)
    pct = 100 * median(1 - b / a for a, b in ab)
    print(mode, n, rows, f"{a0:.2f} {b0:.2f} {saved:.3f} {pct:.2f}", sum(b < a for a, b in ab), len(ab))
