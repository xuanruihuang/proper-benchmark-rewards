"""Fraction of cells expressing each truth ligand (max over cell types), vs positives per ligand and logfc_max coverage."""
import anndata, numpy as np, pandas as pd, scipy.sparse
ROOT = "/dev/shm/hxr_opd/ccc"
t = pd.read_csv(ROOT + "/data/ccc_target.csv")
a = anndata.read_h5ad(ROOT + "/data/prep.h5ad")
lab = a.obs["label"].astype(str).values
X = scipy.sparse.csc_matrix(a.layers["counts"])
lf = pd.read_csv(ROOT + "/out/liana_logfc_shuf0.csv")
cov = set(lf["ligand"])
rows = []
for l, g in t.groupby("ligand"):
    if l not in a.var.index:
        rows.append((l, g.response.sum(), np.nan, np.nan, l in cov)); continue
    v = X[:, a.var.index.get_loc(l)].toarray().ravel() > 0
    fr = pd.Series(v).groupby(lab).mean()
    rows.append((l, int(g.response.sum()), round(v.mean(), 4), round(fr.max(), 3), l in cov))
d = pd.DataFrame(rows, columns=["ligand", "positives", "frac_all_cells", "max_frac_in_a_type", "scored_by_logfc"]).sort_values("positives", ascending=False)
print(d.to_string(index=False))
print("positives on ligands never scored by logfc:", d.loc[~d.scored_by_logfc, "positives"].sum(), "of", d.positives.sum())
