#!/usr/bin/env python3
"""check-atom90.py [repo root]: the atom kernels' unit holds every instance the driver can ask for.

atom90_host.cuh names an instance as atomXxxK_(template arguments); atom90_kernels.cuh compiles the instances listed in
its A90_CASE lines and its selectors return null for anything else (the driver then stops at run time). This check makes
that a build-time failure: every constant argument list in the driver, completed with the template's defaults, must be a
listed instance; the selector prototypes in atom90_api.h must repeat the templates' defaults; a listed instance nobody
asks for is reported (compiled for nothing)."""
import os, re, sys
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
src = os.path.join(root, "af3", "src")
rd = lambda n: open(os.path.join(src, n)).read()
bodies = rd("atomffn90ln.cuh") + rd("atomffn90t.cuh")
tmpl = {}
for m in re.finditer(r"template <([^>]*)>\s*\n__global__ void __launch_bounds__\([^)]*\) (atom\w+K)\(", bodies):
    params = []
    for prm in m.group(1).split(","):
        t = prm.split("=")
        params.append((t[0].split()[-1], t[1].strip() if len(t) > 1 else None))
    tmpl[m.group(2)] = params
def full(name, args):
    prm = tmpl[name]
    if len(args) > len(prm): raise SystemExit("%s: too many arguments %s" % (name, args))
    out = list(args)
    for pname, dflt in prm[len(args):]:
        if dflt is None: raise SystemExit("%s<%s>: no default for %s" % (name, ", ".join(args), pname))
        out.append(out[[q[0] for q in prm].index(dflt)] if dflt not in ("true", "false") and not dflt.isdigit() else dflt)
    return tuple(out)
code = lambda text: "\n".join(l.split("//")[0] for l in text.split("\n"))
asked = {}
for m in re.finditer(r"\b(atom\w+K)_\(([^()]*)\)", code(rd("atom90_host.cuh"))):
    args = [a.strip() for a in m.group(2).split(",")]
    if args == ["a..."] or args == ["T... a"]: continue
    if not all(a in ("true", "false") or a.isdigit() for a in args):
        raise SystemExit("atom90_host.cuh: %s_(%s) is not a list of constants" % (m.group(1), m.group(2)))
    asked.setdefault((m.group(1), full(m.group(1), args)), 0)
    asked[(m.group(1), full(m.group(1), args))] += 1
listed = set()
for m in re.finditer(r"A90_CASE\(.*?bits\(([^()]*)\), (atom\w+K)<([^<>]*)>\)", code(rd("atom90_kernels.cuh"))):
    inst = (m.group(2), full(m.group(2), [a.strip() for a in m.group(3).split(",")]))
    if inst in listed: raise SystemExit("atom90_kernels.cuh: %s<%s> listed twice" % (inst[0], ", ".join(inst[1])))
    listed.add(inst)
bad = 0
for inst in sorted(asked):
    if inst not in listed:
        print("MISSING in atom90_kernels.cuh: %s<%s>" % (inst[0], ", ".join(inst[1]))); bad += 1
for inst in sorted(listed - set(asked)):
    print("note: %s<%s> is compiled and never asked for" % (inst[0], ", ".join(inst[1])))
api = code(rd("atom90_api.h"))
for name, prm in sorted(tmpl.items()):
    protos = [[(p.split("=")[1].strip() if "=" in p else None) for p in m.group(1).split(",")]
              for m in re.finditer(r"\b%sSel\(([^()]*)\)\s*[;{]" % name[:-1], api)]
    if not protos:
        if any(k[0] == name for k in asked): print("NO SELECTOR for %s" % name); bad += 1
        continue
    want = [d if d in (None, "true", "false") or (d or "").isdigit() else "?" for _, d in prm]
    # (a default that names another parameter - QKV_E8 = E8 - is an inline overload one argument shorter that passes it on)
    n = want.index("?") if "?" in want else len(want)
    if not any(len(sel) == n and sel == want[:n] for sel in protos) or ("?" in want and not any(len(sel) == len(want) for sel in protos)):
        print("DEFAULTS differ for %s: template %s, selectors %s" % (name, want, protos)); bad += 1
print("check-atom90: %d instances asked for, %d listed, %d kernel templates, %s" % (len(asked), len(listed), len(tmpl), "FAILED" if bad else "ok"))
sys.exit(1 if bad else 0)
