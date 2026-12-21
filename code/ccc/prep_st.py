"""L3: rebuild the OP v1 source-target dataset object (mouse_brain_atlas: load -> filter_genes_cells),
then log_cp10k as the v1 _liana() does, and export: (1) h5 with CSR counts/logcounts for R liana;
(2) ccc_target_st.csv (source, target, response). No gene-symbol mapping in this dataset (v1 has none)."""
import numpy as np, pandas as pd, scipy.sparse, scanpy as sc, h5py

ROOT = "/dev/shm/hxr_opd/ccc"
D = "/data/hxr/openproblems_denoise/data/ccc_st"
a = sc.read(D + "/allen_brain.h5ad")
print("raw", a.shape, "X dtype", a.X.dtype, "issparse", scipy.sparse.issparse(a.X))
print("obs cols", list(a.obs.columns), "uns keys", list(a.uns.keys()))
t = a.uns["ccc_target"]
print("ccc_target", type(t), getattr(t, "shape", None), list(getattr(t, "columns", [])))
print("target_organism", a.uns.get("target_organism"))
# OP data/utils.filter_genes_cells
if "var_names_all" not in a.uns:
    a.uns["var_names_all"] = a.var.index.to_numpy()
sc.pp.filter_genes(a, min_cells=1)
sc.pp.filter_cells(a, min_counts=2)
print("after filter", a.shape)
x = a.X.data if scipy.sparse.issparse(a.X) else np.asarray(a.X).ravel()
print("X integer-valued:", bool(np.all(np.mod(x[:100000], 1) == 0)), "max", x.max())
if not isinstance(a.obs["label"].dtype, pd.CategoricalDtype):
    a.obs["label"] = a.obs["label"].astype("category")
cats = list(a.obs["label"].cat.categories)
print("n labels", len(cats))
tgt = a.uns["ccc_target"][["source", "target", "response"]].copy()
tgt["response"] = tgt["response"].astype(int)
# v1 check_dataset assertions
assert not tgt[["source", "target"]].duplicated().any()
assert set(tgt["response"].unique()) <= {0, 1}
assert set(tgt["source"]) <= set(cats) and set(tgt["target"]) <= set(cats), "truth labels not in categories"
print("truth rows", len(tgt), "positives", int(tgt.response.sum()), "base rate", tgt.response.mean())
print("truth sources", tgt.source.nunique(), "targets", tgt.target.nunique(), "self pairs", int((tgt.source == tgt.target).sum()))
a.layers["counts"] = scipy.sparse.csr_matrix(a.X)
X = sc.pp.normalize_total(a, target_sum=1e4, inplace=False)["X"]
X = scipy.sparse.csr_matrix(X)
a.layers["logcounts"] = X.log1p()
with h5py.File(D + "/prep_st_for_r.h5", "w") as f:
    for ln in ["counts", "logcounts"]:
        m = scipy.sparse.csr_matrix(a.layers[ln]); m.sort_indices()
        g = f.create_group(ln)
        g["data"] = m.data.astype(np.float64); g["indices"] = m.indices.astype(np.int32); g["indptr"] = m.indptr.astype(np.int64)
    f["genes"] = np.array(a.var.index.astype(str), dtype="S")
    f["cells"] = np.array(a.obs.index.astype(str), dtype="S")
    f["label"] = np.array(a.obs["label"].astype(str), dtype="S")
    f["label_levels"] = np.array(cats, dtype="S")
tgt.to_csv(D + "/ccc_target_st.csv", index=False)
pd.Series(cats).to_csv(D + "/labels_st.csv", index=False, header=["label"])
print("done", a.layers["counts"].nnz)
