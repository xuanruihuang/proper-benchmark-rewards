"""Score R liana 0.1.9 outputs as OP v1 does and compare with published results.json.
Gate (plan §9): >= 6 LIANA scores equal to the published values at 4 decimals (AUPRC and OR both)."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/data/hxr/openproblems_denoise/code/ccc")
from ccc_metric import score_all, aggregate_method_scores
ROOT = "/dev/shm/hxr_opd/ccc"
tgt = pd.read_csv(ROOT + "/data/ccc_target.csv")
pub = {r["method_id"]: r["metric_values"] for r in json.load(open(ROOT + "/src/results.json"))}
n_ok = 0
cols = {"logfc": "logfc_comb", "sca": "LRscore", "natmi": "edge_specificity", "connectome": "weight_sc", "cellphonedb": "lr.mean"}
for m, c in cols.items():
    f = f"{ROOT}/out/liana_{m}_shuf0.csv"
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f)
    d["score"] = np.where(d["pvalue"] <= 0.05, d["lr.mean"], 0) if m == "cellphonedb" else d[c]
    for how in ("max", "sum"):
        a, o, h = score_all(tgt, aggregate_method_scores(d, how))
        p = pub[f"{m}_{how}"]
        ok4 = abs(round(a, 4) - round(p["auprc"], 4)) < 1e-9 and abs(round(o, 4) - round(p["odds_ratio"], 4)) < 1e-9
        n_ok += ok4
        print(f"{m}_{how:3s} AUPRC {a:.6f} pub {p['auprc']:.6f} | OR {o:.6f} pub {p['odds_ratio']:.6f} | hits {h} | match4dp {ok4}")
print(f"GATE {'PASS' if n_ok >= 6 else 'FAIL'}: {n_ok} LIANA scores match at 4 decimals (need >= 6)")
