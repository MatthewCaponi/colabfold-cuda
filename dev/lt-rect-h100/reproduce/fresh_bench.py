"""After-build tests. Run after narrow_bench.py."""
import narrow_bench as br
br.out=br.root/"fresh_runs"
br.out.mkdir()
for n in (678,654,687,882):
    for i,a in enumerate("AB"):
        r=br.trial(n,a,"trace",i,trace=True)
        taken=[p[3] for p in r["picks"] if 'compact' in p[4]]
        assert taken==([{678:"201",654:"197",687:"201",882:"165"}[n]] if a=='B' else [])
    br.block(n,"ABBA","panel" if n==678 else "draw")
print("COMPLETE fresh",flush=True)
