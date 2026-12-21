"""Post hoc (round 9, reviewer's suggestion, 12-12): control for the normalization-target result (E9, Fig 2b).
Does an expert method (MAGIC v1.1, the only expert method in out/sensitivity) also lose its primary-metric standing when the
target changes from 1e4 to each dataset's median test depth, or does it move the other way?
Gain = 100 * (MAGIC v1.0.0 - method) / MAGIC v1.0.0 on the platform primary metric, per dataset.
Usage: 32_norm_target_control.py   (run from the project root on the server; writes out/analysis/norm_target_control.json)
"""
import json, glob
import numpy as np

K = ("platform|1e4|all", "platform|median_test_depth|all")
R = {}
for f in sorted(glob.glob("out/sensitivity/*.json")):
    j = json.load(open(f))
    S = j["scores"]
    R[j["dataset"]] = {m: [100 * (S["magic"][k] - S[m][k]) / S["magic"][k] for k in K] for m in ("ttt", "magic_v11")}
out = {"per_dataset": R, "summary": {}}
for m in ("ttt", "magic_v11"):
    a, b = [R[d][m][0] for d in R], [R[d][m][1] for d in R]
    out["summary"][m] = dict(n=len(a), better_1e4=int(sum(x > 0 for x in a)), better_median_depth=int(sum(x > 0 for x in b)),
                             median_gain_1e4=float(np.median(a)), median_gain_median_depth=float(np.median(b)))
    print(m, out["summary"][m])
json.dump(out, open("out/analysis/norm_target_control.json", "w"), indent=1)
