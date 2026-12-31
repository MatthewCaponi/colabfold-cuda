#!/usr/bin/env python3
"""Fail loudly if two non-RDC CUDA objects define the same __device__/__constant__ symbol.

In non-RDC compilation (-rdc=false), nvcc gives each TU its own private STB_LOCAL copy of any
__device__ / __constant__ variable it defines. If two linked objects define the same symbol
(e.g. fl90::LF_FL_PVOVF or LF_DT_OFF), writes in one TU silently miss the reader in the other.
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys


def defined_device_objects(obj_path, cuobjdump="cuobjdump"):
    """Return the set of defined non-internal STT_OBJECT device symbols in obj_path."""
    proc = sp.run([cuobjdump, "-symbols", str(obj_path)], stdout=sp.PIPE, stderr=sp.STDOUT, text=True)
    if proc.returncode != 0:
        # Objects without device code (e.g. pure host standalone.o) produce an empty/no-fatbin message.
        if "does not contain any" in proc.stdout or "No ELF" in proc.stdout:
            return set()
        raise RuntimeError(f"cuobjdump -symbols failed on {obj_path}: {proc.stdout.strip()}")
    syms = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) < 4 or parts[0] != "STT_OBJECT":
            continue
        # Undefined symbols have 'U' right before the symbol name:
        #   STT_OBJECT  STB_WEAK  STV_DEFAULT  U  .nv.reservedSmem.offset0
        # Defined symbols have 4 columns:
        #   STT_OBJECT  STB_LOCAL STV_DEFAULT     _ZN4fl9011LF_FL_PVOVFE
        if len(parts) >= 5 and parts[3] == "U":
            continue
        sym = parts[-1]
        if sym.startswith(".") or "_INTERNAL_" in sym:
            continue
        # Ignore per-TU compiler-generated string/constant tables if any.
        if re.match(r"^__nv_", sym):
            continue
        syms.add(sym)
    return syms


def check_objects(obj_paths, cuobjdump="cuobjdump"):
    """Return dict of {symbol: [obj_paths...]} for any symbol defined in >1 object."""
    owners = {}
    for p in obj_paths:
        for sym in defined_device_objects(p, cuobjdump=cuobjdump):
            owners.setdefault(sym, []).append(str(p))
    return {sym: sorted(paths) for sym, paths in owners.items() if len(paths) > 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", nargs="+", type=Path, help="Object files (.o) to inspect")
    parser.add_argument("--cuobjdump", default=shutil.which("cuobjdump") or "cuobjdump")
    parser.add_argument("--allow", action="append", default=[], help="Explicitly allowlisted symbol name")
    args = parser.parse_args()
    allow = set(args.allow)
    dups = {k: v for k, v in check_objects(args.objects, cuobjdump=args.cuobjdump).items() if k not in allow}
    if dups:
        print("ERROR: Duplicate non-RDC device/constant symbols across translation units:", file=sys.stderr)
        for sym, paths in sorted(dups.items()):
            print(f"  {sym}: {', '.join(paths)}", file=sys.stderr)
        return 1
    print(f"Checked {len(args.objects)} objects: 0 duplicate non-RDC device/constant symbols.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
