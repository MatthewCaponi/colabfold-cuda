"""Compare opt-in sparse schedules, measuring two warm calls per process.

python3 -B -u compare_extra.py DEADLINE --tokens 800 1200 --plan 2 --quartets 2 --out results
DEADLINE is the absolute Unix time by which this process should finish. Use
a new output directory on each invocation. The provider has a separate timer.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import time

from trial import ROOT, STAGES, run


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deadline", type=int, help="absolute Unix time (seconds)")
    parser.add_argument("--tokens", nargs="+", type=int, choices=(600, 800, 1000, 1200, 1400), default=[800, 1200])
    parser.add_argument("--plan", type=int, choices=(1, 2), default=2)
    parser.add_argument("--baseline", type=int, choices=(0, 1), default=0)
    parser.add_argument("--quartets", type=int, default=2, help="ABBA, BAAB, ... per length")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.baseline >= args.plan or args.quartets < 1 or len(set(args.tokens)) != len(args.tokens):
        parser.error("Expected baseline < plan, positive quartets and unique lengths")
    return args


def check_files(out, n, files):
    """Every diagnostic, cold call and warm call must match all 19 output bytestrings."""
    manifest = json.dumps(files, sort_keys=True, indent=1) + "\n"
    ref = out / f"reference-{n}.json"
    expected = json.loads(ref.read_text()) if ref.exists() else files
    bad = [p for p, digest in files.items()
           if digest != expected.get(p) or digest != files.get("1/" + p.split("/", 1)[1])]
    if bad or len(files) != 57 or files.keys() != expected.keys():
        (out / f"mismatch-{n}.json").write_text(manifest)
        raise ValueError(f"Output mismatch at {n} in {bad}")
    if not ref.exists():
        ref.write_text(manifest)
    return hashlib.sha256(manifest.encode()).hexdigest()


def summarize(rows):
    """Include calls 2 and 3 of every process in completed, untraced quartets."""
    times = {arm: [c for r in rows if r["arm"] == arm for c in r["calls"][1:]]
             for arm in ("A", "B")}
    if len(times["A"]) != len(times["B"]) or len(rows) % 4 or any(r["trace"] for r in rows):
        raise ValueError("Incomplete or traced comparison")
    out = dict(tokens=rows[0]["tokens"], quartets=len(rows) // 4, warm_per_arm=len(times["A"]))
    for stage in STAGES:
        a, b = (mean(c[stage] for c in times[arm]) for arm in ("A", "B"))
        out[f"baseline_{stage}_ms"] = round(a, 5)
        out[f"candidate_{stage}_ms"] = round(b, 5)
        out[f"saved_{stage}_ms"] = round(a - b, 5)
        out[f"gain_{stage}_pct"] = round(100 * (a / b - 1), 5)
    return out


def main(args):
    os.umask(0o077)
    out = args.out.resolve()
    if not (ROOT / "assets.ok").is_file() or not os.access(ROOT / "bench", os.X_OK):
        raise FileNotFoundError("Need verified assets.ok and executable ./bench")
    out.mkdir(parents=True, exist_ok=False)
    logs = out / "logs"
    logs.mkdir()
    plans = {"A": args.baseline, "B": args.plan}
    # Observed start-to-start for the archived dense runs, rounded up.
    estimate = {600: 6.0, 800: 10.0, 1000: 11.5, 1200: 17.5, 1400: 21.0}
    measured = {n: [] for n in args.tokens}
    issued = 0

    def save_summary(status):
        data = dict(status=status, plans=plans, tokens=args.tokens, deadline=args.deadline,
                    requested_quartets_per_length=args.quartets, verified_processes=issued,
                    verified_files=57 * issued, lengths=[summarize(x) for x in measured.values() if x])
        tmp = out / "summary.tmp"
        tmp.write_text(json.dumps(data, indent=2) + "\n")
        tmp.replace(out / "summary.json")
        if status != "running":
            (out / status).touch()
            print(status, json.dumps(data), flush=True)

    with (out / "trials.jsonl").open("x") as stream, (out / "blocks.csv").open("x", newline="") as blocks:
        def trial(n, block, order, pos):
            nonlocal issued
            arm = order[pos - 1]
            trace = block == 0
            log = logs / f"{n}-{block:02d}-{pos}-{arm}.log"
            print(time.strftime("%T", time.gmtime()), log.name, "plan", plans[arm], flush=True)
            rec, files = run(n, plans[arm], trace, log, args.deadline - 2)
            rec.update(block=block, pos=pos, order=order, arm=arm, diagnostic=trace,
                       manifest=check_files(out, n, files))
            stream.write(json.dumps(rec) + "\n")
            stream.flush()
            issued += 1
            return rec

        writer = None
        save_summary("running")
        try:
            for block in range(1, args.quartets + 1):
                order = "ABBA" if block % 2 else "BAAB"
                for n in args.tokens:
                    # Verify every active path once, outside the timed quartets. The
                    # first timed A must match the diagnostic's output before B runs.
                    diagnostic = ("AB" if args.baseline else "B") if block == 1 else ""
                    if time.time() + (4 + len(diagnostic)) * estimate[n] * 1.10 + 4 > args.deadline:
                        return save_summary("partial")
                    for pos in range(1, len(diagnostic) + 1):
                        trial(n, 0, diagnostic, pos)
                    start = time.monotonic()
                    rows = [trial(n, block, order, p) for p in range(1, 5)]
                    estimate[n] = (time.monotonic() - start) / 4
                    stats = dict(block=block, order=order, baseline=args.baseline,
                                 candidate=args.plan, **summarize(rows))
                    if writer is None:
                        writer = csv.DictWriter(blocks, fieldnames=stats)
                        writer.writeheader()
                    writer.writerow(stats)
                    blocks.flush()
                    measured[n].extend(rows)
                    save_summary("running")
                    print("quartet", n, block, order, "saved total", stats["saved_total_ms"],
                          "ms, trunk", stats["saved_trunk_ms"], "ms", flush=True)
        except subprocess.TimeoutExpired:
            if time.time() + 4 >= args.deadline:
                return save_summary("partial")
            save_summary("failed")
            raise
        except Exception:
            save_summary("failed")
            raise
    save_summary("complete")


if __name__ == "__main__":
    main(options())
