"""E5 helper: number of eligible deep cells per dataset (rules of 14_downsample_truth.py), written to
out/truth/eligible.json so the E5 job list can be built. Reads only the count totals."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

FULL_LENGTH = ("allen_brain_atlas", "mouse_hspc_nestorowa2016")
out = {}
for d in opd.DATASETS:
    Xtr, Xte, _ = opd.load_platform_split(d)
    depth = np.asarray(Xtr.sum(1)).ravel() + np.asarray(Xte.sum(1)).ravel()
    n = len(depth) if d in FULL_LENGTH else int((depth >= 20_000).sum())
    out[d] = dict(n_cells=int(len(depth)), n_eligible=n, depth_median=float(np.median(depth)),
                  depth_q90=float(np.quantile(depth, 0.9)), full_length=d in FULL_LENGTH)
    print(d, out[d], flush=True)
os.makedirs(os.path.join(opd.ROOT, "out", "truth"), exist_ok=True)
json.dump(out, open(os.path.join(opd.ROOT, "out", "truth", "eligible.json"), "w"), indent=1)
