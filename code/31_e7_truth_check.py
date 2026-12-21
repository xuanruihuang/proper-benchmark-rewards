"""Post hoc check (round 7, 12-12): the E7 truth settings (25_e7_predictions.py) include mouse_blood_olsson_labelled,
the read-count dataset that was removed from the downsampled-truth analysis (E5) as a deviation. Recompute every
truth-based number of the reward-ablation section with and without it. Read-only.
Usage: 31_e7_truth_check.py   (run from the project root on the server)
"""
import os, glob, json
import numpy as np

EV = "out/e7/eval"
OLS = "mouse_blood_olsson_labelled"
ev = {}
for f in glob.glob(os.path.join(EV, "*.npz")):
    prog, st = os.path.basename(f)[:-4].split("__")
    if not st.startswith("truth_"):
        continue
    z = np.load(f)
    if "truth_mse" in z.files and "ref_magic_truth_mse" in z.files:
        ev.setdefault(prog, {})[st] = float(np.mean(z["truth_mse"]) - np.mean(z["ref_magic_truth_mse"]))

out = {}
for drop in (False, True):
    tag = "without_olsson" if drop else "all"
    res = {}
    for prog, d in sorted(ev.items()):
        dd = {k: v for k, v in d.items() if not (drop and OLS in k)}
        res[prog] = dict(n=len(dd), worse=int(sum(v > 0 for v in dd.values())), better=int(sum(v < 0 for v in dd.values())),
                         median_gain=float(-np.median(list(dd.values()))))
    # prediction (b), truth part: R1/R2 better than same-seed R0 on truth in more than half of the settings
    pb = {}
    for R in ("R1", "R2"):
        for s in range(5):
            a, b = "a_R0_s%d" % s, "a_%s_s%d" % (R, s)
            if a in ev and b in ev:
                ks = [k for k in ev[a] if k in ev[b] and not (drop and OLS in k)]
                pb["%s_s%d" % (R, s)] = float(np.mean([ev[b][k] < ev[a][k] for k in ks]))
    out[tag] = dict(programs=res, pred_b_truth_frac=pb)
    print("==", tag)
    for prog, r in res.items():
        print("  %-10s n %d  worse than MAGIC %d  better %d  median gain %.4f" % (prog, r["n"], r["worse"], r["better"], r["median_gain"]))
    print("  pred b truth (frac of settings R better than R0):", {k: round(v, 2) for k, v in pb.items()})
print("olsson per program (program - MAGIC):", {p: round(d[k], 4) for p, d in ev.items() for k in d if OLS in k})
json.dump(out, open("out/analysis/e7_truth_check.json", "w"), indent=1)
