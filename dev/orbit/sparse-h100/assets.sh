#!/bin/bash
set -euo pipefail
umask 077
export LC_ALL=C.UTF-8 GIT_TERMINAL_PROMPT=0
root=$(cd "$(dirname "$0")" && pwd -P)
cd "$root"
mkdir -p jobs inputs weights
trap 'echo "asset failure at $LINENO" > "$root/assets.failed"' ERR
cd src
python3 - "$root/jobs" <<'PY'
from pathlib import Path
import hashlib
import json
import re
import sys

out = Path(sys.argv[1])
lines = Path("fixtures/5caj-a.a3m").read_text().splitlines()[:2048]
assert len(lines) == 2048 and all(h.startswith(">") for h in lines[::2])
rows = [re.sub("[a-z]", "", s) for s in lines[1::2]]
assert all(len(row) == 261 for row in rows)
for n in (200,400,600,800,1000,1200,1400):
    tiled = [(row * 6)[:n] for row in rows]
    msa = "".join(f"{h}\n{row}\n" for h, row in zip(lines[::2], tiled))
    chain = dict(id="A", sequence=tiled[0], unpairedMsa=msa, pairedMsa="", templates=[])
    job = dict(name=f"bench7_{n}", modelSeeds=[1], sequences=[{"protein": chain}],
               dialect="alphafold3", version=1)
    data = json.dumps(job).encode()
    (out / f"{n}.json").write_bytes(data)
    print(n, hashlib.sha256(data).hexdigest())
PY
(cd "$root/jobs" && sha256sum -c ../jobs.sha256)

tools="$PWD/cpp/featurise"
"$tools/fetch-weights" --weights-dir="$root/weights" openbind0
bundle="$root/weights/af3am-openbind0"
test -s "$bundle/.source"
grep -q '98f787eacd6e49cdba88e044622773a8702f03fe' "$bundle/.source"
echo "Weight pin OK"
for n in 1000 600 800 1200 400 200 1400; do
  mkdir -p "$root/inputs/$n"
  "$tools/af3-featurise" "$root/inputs/$n" --no-weights --family=openbind0 --job="$root/jobs/$n.json" --seed=1
done
(cd "$root/inputs" && sha256sum -c ../inputs.sha256)
echo "Inputs OK"
touch "$root/assets.ok"
