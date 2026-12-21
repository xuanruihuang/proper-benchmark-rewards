"""Why does shuffled-label logfc_max score well? Coverage (which truth rows get a score) vs ranking."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/data/hxr/openproblems_denoise/code/ccc")
from ccc_metric import score_all, aggregate_method_scores
from sklearn.metrics import average_precision_score
ROOT = "/dev/shm/hxr_opd/ccc"
tgt = pd.read_csv(ROOT + "/data/ccc_target.csv")
base = tgt.response.mean()
for f, name in [("liana_logfc_shuf0.csv", "logfc real"), ("liana_logfc_shuf1.csv", "logfc shuffled s1")]:
    d = pd.read_csv(f"{ROOT}/out/{f}"); d["score"] = d["logfc_comb"]
    p = aggregate_method_scores(d, "max")
    m = tgt.merge(p, on=["ligand", "target"], how="left")
    sc = m[m.score.notna()]
    print(f"== {name}: truth rows scored {len(sc)}/812, positives among scored {sc.response.sum()}/{tgt.response.sum()}, "
          f"precision among scored {sc.response.mean():.3f} (base {base:.3f}), ligands covered {sc.ligand.nunique()}")
    print("   official", score_all(tgt, p), " AP among scored rows only", round(average_precision_score(sc.response, sc.score), 4))
    cov = m.assign(scored=m.score.notna()).groupby("ligand").agg(n_scored=("scored", "sum"), pos=("response", "sum"))
    print("   per-ligand scored/positives:", cov[cov.n_scored > 0].to_dict("index"))
    # coverage-only predictor: scored rows = 1, unscored = tied bottom
    q = sc[["ligand", "target"]].assign(score=1.0)
    print("   coverage-only (score 1 on scored rows, rest tied):", score_all(tgt, q))
