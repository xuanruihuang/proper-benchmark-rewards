"""POST HOC (written after seeing per-ligand positives): sign-reversed ligand-expression control.
Score(l, t) = -(mean log expression of ligand l over all cells), all resource ligands x all targets. Uses no labels."""
import sys, numpy as np, pandas as pd, anndata
sys.path.insert(0, "/data/hxr/openproblems_denoise/code/ccc")
from ccc_metric import join_truth_and_pred, auprc_gt, odds_ratio_gt
from sklearn.metrics import average_precision_score
ROOT = "/dev/shm/hxr_opd/ccc"
tgt = pd.read_csv(ROOT + "/data/ccc_target.csv"); N = len(tgt)
res = pd.read_csv(ROOT + "/data/consensus_liana019.csv")
a = anndata.read_h5ad(ROOT + "/data/prep.h5ad")
types = list(a.obs["label"].cat.categories)
gm = pd.Series(np.asarray(a.layers["logcounts"].mean(axis=0)).ravel(), index=a.var.index)
rows = []
for l in res["ligand_genesymbol"].unique():
    subs = l.split("_")
    if all(s in gm.index for s in subs):
        v = -min(gm[s] for s in subs)
        rows += [(l, t, v) for t in types]
p = pd.DataFrame(rows, columns=["ligand", "target", "score"])
gt = join_truth_and_pred(tgt, p); gt["score"] = gt["score"].astype(float)
rng = np.random.default_rng(20261130)
ligs = sorted(tgt.ligand.unique()); groups = {l: gt[gt.ligand == l] for l in ligs}
ba, bh = [], []
for _ in range(1000):
    g = pd.concat([groups[ligs[i]] for i in rng.choice(len(ligs), len(ligs))], ignore_index=True)
    if g.response.sum() == 0: continue
    ba.append(auprc_gt(g)); bh.append(odds_ratio_gt(g, N, return_hits=True)[1])
o, h = odds_ratio_gt(gt, N, return_hits=True)
print(f"POSTHOC_neg_ligand_global_expr: n_scored {int(tgt.merge(p, on=['ligand','target']).shape[0])} AP {average_precision_score(gt.response.astype(int), gt.score):.4f} "
      f"AUPRC {auprc_gt(gt):.4f} [{np.percentile(ba,2.5):.4f}, {np.percentile(ba,97.5):.4f}] OR {o:.4f} hits {h} [{np.percentile(bh,2.5):.0f}, {np.percentile(bh,97.5):.0f}]")
