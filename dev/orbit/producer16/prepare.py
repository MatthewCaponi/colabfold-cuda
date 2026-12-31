"""Rebuild both measured input trees and check their manifest bytes."""
import hashlib
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
src=here.parents[2]/'af3'/'src'
reader=here.parent/'vstrip'
subprocess.run([sys.executable,'-B',str(reader/'build.py')],cwd=reader,check=True)
subprocess.run([sys.executable,'-B',str(here/'cpu.py')],cwd=here,check=True)
for variant,evidence in [('baseline','evidence'),('pipeline','prefetch')]:
    out=here/('fresh-'+variant)
    out.mkdir()
    subprocess.run([sys.executable,'-B',str(here/'build.py'),str(src)],cwd=out,check=True)
    manifest=(here/evidence/'SHA256SUMS').read_bytes().replace(b'\r\n',b'\n')
    for line in manifest.decode().splitlines():
        digest,name=line.split()
        if name in ('math.inc','col.inc'):source=out/name
        elif name in ('candidate.cuh','project.cuh'):source=here/variant/name
        elif name=='row_src.cuh':source=reader/name
        elif name.endswith('.cuh'):source=src/name
        else:source=here/name
        raw=source.read_bytes().replace(b'\r\n',b'\n')
        if hashlib.sha256(raw).hexdigest()!=digest: raise ValueError(name)
        (out/name).write_bytes(raw)
    (out/'SHA256SUMS').write_bytes(manifest)
    print(variant,'input hashes verified')
