"""Run three sparse predictions of one Bench7 input in a fresh process."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent
ROW = re.compile(
    r"^fold 1: trunk (\d+\.\d+) ms \(11 passes\), diffusion (\d+\.\d+) ms "
    r"\(200 steps x 5\), confidence (\d+\.\d+) ms, total (\d+\.\d+) ms$", re.M)
STAGES = ("trunk", "diffusion", "confidence", "total")
SPARSE = re.compile(r"\[FL_SP_TRACE\] n=(\d+) mode=(\d+) lm64_cfg=(-?\d+) calls=(\d+)")


def parse(log, n, trace):
    bad = re.search(r"pv-redo:|overflowed|non-finite|partial trace|CUPTI dropped|skipped timing|"
                    r"GPU kernel time |--toma|--no-fp8|trunk: converged", log, re.I)
    if bad:
        raise ValueError(f"Rejected run ({bad.group()})")
    rows = ROW.findall(log)
    if len(rows) != 3 or log.count("fold 1: trunk") != 3:
        raise ValueError("Expected three complete R10 S5 T200 fold lines")
    if log.count(f"; {n} tokens (--approx=2 --spatt)") != 3:
        raise ValueError(f"Expected three --spatt calls at {n} tokens")
    if log.count(f"trunk: {n} tokens, 1024 MSA rows,") != 3:
        raise ValueError("Missing MSA rows")
    hits = log.count("[ORBIT]")
    sparse = SPARSE.findall(log)
    if trace:
        if not hits:
            raise ValueError("Missing [ORBIT] dispatch trace")
        if not any(int(length) == n and mode == "2" and int(count) > 0
                   for length, mode, _, count in sparse):
            raise ValueError(f"Missing active mode-2 sparse dispatch at {n} tokens")
    elif hits or sparse:
        raise ValueError("Unexpected dispatch trace")
    return [dict(zip(STAGES, map(float, row))) for row in rows], hits


def hashes(out):
    stems = ["fold"] + [f"fold_sample{i}" for i in range(5)]
    names = {s + ext for s in stems for ext in (".cif", "_confidences.json", "_summary_confidences.json")}
    names.add("fold_ranking_scores.csv")
    result = {}
    for i in (1, 2, 3):
        folder = out / str(i)
        if {p.name for p in folder.iterdir()} != names:
            raise ValueError(f"Expected 19 prediction outputs in {folder}")
        for name in sorted(names):
            f = folder / name
            if not f.stat().st_size:
                raise ValueError(f"Empty output {f}")
            with f.open("rb") as source:
                sha = hashlib.sha256()
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    sha.update(chunk)
            result[f"{i}/{name}"] = sha.hexdigest()
    return result


def run(n, plan, trace, logpath, deadline):
    if plan not in (0, 1, 2) or (trace and not plan):
        raise ValueError("Expected plan 0, 1 or 2 and tracing only on an enabled arm")
    with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="orbit-fold-") as tmp:
        out = Path(tmp)
        inp = str(ROOT / "inputs" / str(n))
        for i in (1, 2, 3):
            (out / str(i)).mkdir()
        paths = ",".join(str(out / str(i) / "fold.cif") for i in (1, 2, 3))
        cmd = [str(ROOT / "bench"), ",".join([inp] * 3),
               f"--bundle={ROOT / 'weights/af3am-openbind0'}", "--family=openbind0",
               "--recycles=10", "--samples=5", "--steps=200", "--seed=1",
               "--approx=2", "--spatt", "--out=" + paths]
        env = {k: v for k, v in os.environ.items() if not k.startswith("AF3_")}
        env["AF3_ORBIT_PLAN"] = str(plan)
        if trace:
            env["AF3_ORBIT_TRACE"] = "1"
            env["AF3_FL_SP_TRACE"] = "1"
        stdout = out / "run.stdout"
        errpath = out / "run.stderr"
        start = time.time()
        timeout = min(120, deadline - start)
        if timeout <= 0:
            raise TimeoutError("Retrieval deadline")
        try:
            with stdout.open("xb") as stream, errpath.open("xb") as err:
                subprocess.run(cmd, env=env, cwd=ROOT / "src", stdout=stream, stderr=err,
                               timeout=timeout, check=True)
                elapsed = time.time() - start
        finally:
            with logpath.open("xb") as dest:
                dest.write(stdout.read_bytes())
                stderr = errpath.read_bytes()
                if stderr:
                    dest.write(b"\n--- stderr ---\n" + stderr)
        log = logpath.read_text(errors="replace")
        calls, hits = parse(log, n, trace)
        rec = dict(tokens=n, plan=plan, trace=trace, trace_count=hits, start=start, elapsed=elapsed,
                   calls=calls, log=logpath.name, log_sha256=hashlib.sha256(logpath.read_bytes()).hexdigest())
        return rec, hashes(out)
