"""E1 summary: the AI papers' own protocol (openproblems v1.0.0 datasets; headline = mean of the normalised MSE and
the normalised reversed Poisson, each scaled between no denoising (0) and perfect denoising (1)).

Reads out/runs/<name>/f0.9_s<seed>/*.npz for name in pancreas_v1, pbmc_v1, tms_lung_v1 and writes
out/analysis/e1_summary.json with, per dataset x seed x method: raw MSE, reversed Poisson, both normalised parts,
headline, U1, U2, and the per-seed share of the headline gain over MAGIC v1.0.0 that comes from the Poisson part.
Seed 0 also prints the reproduction check against the values printed in the TTT-Discover repository's notebook
(results/denoising/benchmark_denoising.ipynb @6c40e82).
Usage: 13_e1_summary.py [--check]
"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

NAMES = ["pancreas_v1", "pbmc_v1", "tms_lung_v1"]
NOTEBOOK = {  # seed 0, printed in the notebook: (mse, poisson, headline)
    "pbmc_v1": dict(nd=(0.270974, 0.301199), perfect=(0.0, 0.043644), magic=(0.18866, 0.04946, 0.64061),
                    ttt=(0.15391, 0.04750, 0.70852)),
    "tms_lung_v1": dict(nd=(0.262132, 0.206879), perfect=(0.0, 0.027011), magic=(0.1840, 0.0298, 0.64),
                        ttt=(0.1361, 0.0292, 0.73)),
}


def load(d):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(f)
        m = os.path.basename(f)[:-4]
        out[m] = dict(raw=float(z["full__raw"].mean()), u1=float(z["full__u1"].mean()),
                      u2=float(z["full__u2"].mean()),
                      pois=float(z["platform_poisson_reversed"]) if "platform_poisson_reversed" in z else None)
    return out


res = {}
for name in NAMES:
    for d in sorted(glob.glob(os.path.join(opd.ROOT, "out", "runs", name, "f0.9_s*"))):
        seed = int(d.rsplit("_s", 1)[1])
        r = load(d)
        if "nd" not in r or "perfect" not in r or r["perfect"]["pois"] is None:
            continue
        nd, pf = r["nd"], r["perfect"]
        for m, v in r.items():
            v["mse_norm"] = (nd["raw"] - v["raw"]) / (nd["raw"] - pf["raw"])
            v["pois_norm"] = (nd["pois"] - v["pois"]) / (nd["pois"] - pf["pois"]) if v["pois"] is not None else None
            v["headline"] = (v["mse_norm"] + v["pois_norm"]) / 2 if v["pois_norm"] is not None else None
        if "magic" in r:
            mg = r["magic"]
            for m, v in r.items():
                if v["headline"] is None or m == "magic":
                    continue
                gain = v["headline"] - mg["headline"]
                v["headline_gain"] = gain
                v["poisson_share"] = ((v["pois_norm"] - mg["pois_norm"]) / 2) / gain if abs(gain) > 1e-12 else None
        res.setdefault(name, {})[seed] = r

os.makedirs(os.path.join(opd.ROOT, "out", "analysis"), exist_ok=True)
json.dump(res, open(os.path.join(opd.ROOT, "out", "analysis", "e1_summary.json"), "w"), indent=1)

for name in NAMES:
    for seed, r in sorted(res.get(name, {}).items()):
        print("== %s seed %d" % (name, seed))
        for m in sorted(r):
            v = r[m]
            print("  %-14s raw %.5f pois %s  mse_n %.3f pois_n %s headline %s  u1 %.5f u2 %.5f" % (
                m, v["raw"], "%.5f" % v["pois"] if v["pois"] is not None else "-", v["mse_norm"],
                "%.3f" % v["pois_norm"] if v["pois_norm"] is not None else "-",
                "%.4f" % v["headline"] if v["headline"] is not None else "-", v["u1"], v["u2"]))
if "--check" in sys.argv:
    print("== reproduction check (seed 0) against the TTT-Discover notebook")
    for name, ref in NOTEBOOK.items():
        r = res.get(name, {}).get(0)
        if r is None:
            print(name, "not run"); continue
        for m, vals in ref.items():
            if m not in r:
                print(name, m, "not run"); continue
            got = [r[m]["raw"], r[m]["pois"]] + ([r[m]["headline"]] if len(vals) > 2 else [])
            diff = [abs(a - b) for a, b in zip(got, vals)]
            print("  %s %-8s ours %s  notebook %s  max|diff| %.5f" % (
                name, m, ["%.5f" % g for g in got], list(vals), max(diff)))
