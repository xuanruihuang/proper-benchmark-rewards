import sys, json, importlib.util
M = sys.argv[1]
import numpy as np
sys.path.insert(0, "/data/hxr/openproblems_denoise/code")
spec = importlib.util.spec_from_file_location("a", "/data/hxr/openproblems_denoise/code/03_analyze_interim.py")
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
QS = ["q0.025", "q0.050", "q0.100", "q0.250", "full"]
TQ = {l: a.table(0.5, l) for l in QS}
out = {}
for d in a.opd.DATASETS:
    if not a.seeds_for(d, 0.5):
        continue
    row = {}
    for l in QS:
        T = TQ[l]
        row[l] = {}
        for c in ("raw", "u1", "u2"):
            dn = a.delta_norm(T, d, M, c)
            mu, ses, sec, fl = a.floor(T, d, "magic", M, c)
            row[l][c] = dict(dnorm=float(dn.mean()), diff=mu, floor=fl, nseeds=len(dn))
    out[d] = row
json.dump(out, open("/data/hxr/openproblems_denoise/out/analysis/%s_depth_curve_interim.json" % M + "", "w"), indent=1)
for d, r in out.items():
    print("%-28s" % d, " | ".join("%s raw%+.3f%s u1%+.3f%s u2%+.3f%s" % (
        l, r[l]["raw"]["dnorm"], "*" if abs(r[l]["raw"]["diff"]) > r[l]["raw"]["floor"] else "",
        r[l]["u1"]["dnorm"], "*" if abs(r[l]["u1"]["diff"]) > r[l]["u1"]["floor"] else "",
        r[l]["u2"]["dnorm"], "*" if abs(r[l]["u2"]["diff"]) > r[l]["u2"]["floor"] else "") for l in ("q0.025", "q0.050", "full")),
        "seeds", r["full"]["raw"]["nseeds"])
for l in QS:
    for c in ("raw", "u1", "u2"):
        w = sum(r[l][c]["diff"] > r[l][c]["floor"] for r in out.values()); lo = sum(r[l][c]["diff"] < -r[l][c]["floor"] for r in out.values())
        print(l, c, "M better (resolved)", w, "worse", lo, "of", len(out))
