"""E2 helper: the platform's reversed Poisson of the perfect control (test counts as output) on every platform
dataset and seed at train_frac 0.9. The main run's perfect.npz did not store it (no denoised output is involved,
so it only needs the split). Writes out/analysis/perfect_pois.json {dataset: {seed: value}}."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

out = {}
for d in opd.DATASETS:
    for s in range(5):
        Xtr, Xte = opd.get_split(d, 0.9, s)
        out.setdefault(d, {})[s] = opd.platform_poisson_reversed(float(Xtr.sum()), Xte, opd.dense(Xte))
        print(d, s, out[d][s], flush=True)
json.dump(out, open(os.path.join(opd.ROOT, "out", "analysis", "perfect_pois.json"), "w"), indent=1)
