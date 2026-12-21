"""Post hoc (12-15, official layer-2 review): Kendall tau between each criterion's ranking and the error against the
downsampled ground truth, split by which outputs are ranked: (i) conventional methods only (no denoising, MAGIC
v1.0.0, MAGIC v1.1, kNN smoothing, ALRA, DCA, CellMapper, PR #39); (ii) all outputs as in E5 (also the
program-search outputs and the depth-mapped MAGIC). Same data, filters and per-seed construction as e5() in
21_icml_analysis.py. Usage: 36_tau_split.py  (run from the project root on the server)
"""
import os, glob, json
import numpy as np
import scipy.stats

READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
CONV = ["nd", "magic", "magic_v11", "knn", "alra", "dca", "cellmapper", "pr39"]
rows = {}
for dpath in glob.glob(os.path.join("out", "truth", "*_T*_s*")):
    mp = os.path.join(dpath, "meta.json")
    meta = json.load(open(mp)) if os.path.exists(mp) else None
    if not meta or meta.get("skipped"):
        continue
    if meta["dataset"] in READS and not meta["full_length"]:
        continue
    L = {}
    for f in glob.glob(os.path.join(dpath, "*.npz")):
        z = np.load(f)
        L[os.path.basename(f)[:-4]] = {k: z[k] for k in z.files if k != "seconds"}
    rows[(meta["dataset"], meta["T"], meta["seed"])] = L
out = {}
for name, pick in (("conventional", lambda ms: [m for m in ms if m in CONV]),
                   ("all", lambda ms: [m for m in ms if m not in ("truth", "truth_dm")])):
    taus = {c: [] for c in ("raw", "u1", "u2")}
    keys = sorted({(d, T) for d, T, s in rows})
    for d, T in keys:
        S = sorted(s for dd, TT, s in rows if dd == d and TT == T)
        Ls = {s: rows[(d, T, s)] for s in S}
        ms = sorted(set.intersection(*[set(Ls[s]) for s in S]))
        cand = pick(ms)
        for s in S:
            tv = [Ls[s][m]["truth_mse"].mean() for m in cand]
            for c in taus:
                taus[c].append(float(scipy.stats.kendalltau([Ls[s][m][c].mean() for m in cand], tv)[0]))
    out[name] = {c: dict(median=float(np.median(v)), n=len(v)) for c, v in taus.items()}
    out[name]["n_outputs"] = len(cand)
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join("out", "analysis", "tau_split.json"), "w"), indent=1)
