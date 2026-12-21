"""Step 0 (before any method is run): describe the 17 platform datasets and compute the
pre-registered, method-free predictors of where the metric's compression matters most.

Per dataset: cells, genes, train/test depth, s'' = 1e4/N'' quantiles, count type (UMI vs reads),
and J = mean over entries of (log1p(s'' lam) - E[log1p(s'' X)])^2 with lam = N'' * p_c, where p_c is
the pooled training-count profile of the cell's Leiden cluster (no denoising method involved).
J is the platform-metric excess of an exactly-right answer over the metric's own optimum under this
plug-in; J / MSE_nd expresses it in units of the no-denoising control's MSE.
Output: out/describe/<name>.json
"""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

name = sys.argv[1]
out_dir = os.path.join(opd.ROOT, "out", "describe"); os.makedirs(out_dir, exist_ok=True)
t0 = time.time()
Xtr, Xte, uns = opd.load_platform_split(name)
Ntr = np.asarray(Xtr.sum(1)).ravel().astype(float)
Nte = np.asarray(Xte.sum(1)).ravel().astype(float)
s = np.divide(1e4, Nte, out=np.full_like(Nte, np.nan), where=Nte > 0)
full = Xtr + Xte
res = dict(
    name=name, n_cells=int(Xtr.shape[0]), n_genes=int(Xtr.shape[1]),
    organism=str(uns.get("dataset_organism", "")), dataset_name=str(uns.get("dataset_name", "")),
    dataset_summary=str(uns.get("dataset_summary", ""))[:300],
    train_depth_median=float(np.median(Ntr)), test_depth_median=float(np.median(Nte)),
    full_depth_median=float(np.median(Ntr + Nte)), full_depth_q90=float(np.percentile(Ntr + Nte, 90)),
    s_test_median=float(np.nanmedian(s)), s_test_q25=float(np.nanpercentile(s, 25)),
    s_test_q75=float(np.nanpercentile(s, 75)), n_cells_test_zero=int((Nte == 0).sum()),
    max_count=int(full.max()), frac_entries_ge_100=float((full.data >= 100).sum() / full.nnz),
    nnz_frac=float(full.nnz / (full.shape[0] * full.shape[1])),
    mean_compression=float(np.nanmean(np.log1p(s) / s)),
)

# Leiden clusters on training counts (log CP10k, 2000 HVG, 50 PCs, 15 NN, resolution 1)
a = ad.AnnData(X=sp.csr_matrix(Xtr, dtype=np.float32))
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
sc.pp.highly_variable_genes(a, n_top_genes=2000)
sc.pp.pca(a, n_comps=50, mask_var="highly_variable", random_state=0)
sc.pp.neighbors(a, n_neighbors=15, random_state=0)
sc.tl.leiden(a, resolution=1.0, random_state=0, flavor="igraph", n_iterations=2, directed=False)
cl = a.obs["leiden"].astype(int).values
K = cl.max() + 1
M = sp.csr_matrix((np.ones_like(cl, dtype=float), (cl, np.arange(len(cl)))), shape=(K, len(cl)))
prof = np.asarray((M @ Xtr).todense(), dtype=float)
prof /= prof.sum(1, keepdims=True)
res["n_clusters"] = int(K)

# J and the no-denoising control MSE, in cell chunks
J_sum = 0.0; nd_sum = 0.0; n_ent = 0
ok = Nte > 0
idx = np.where(ok)[0]
for c0 in range(0, len(idx), 500):
    ii = idx[c0:c0 + 500]
    P = prof[cl[ii]]
    lam = P * Nte[ii, None]
    si = s[ii]
    T = opd.expected_transform(P, Nte[ii], si, binomial=True)
    J_sum += ((np.log1p(si[:, None] * lam) - T) ** 2).sum()
    Xt = opd.dense(Xte[ii]); Xr = opd.dense(Xtr[ii])
    nd_sum += ((opd.log_cp10k(Xt) - opd.log_cp10k(Xr)) ** 2).sum()
    n_ent += Xt.size
res["J"] = J_sum / n_ent
res["mse_nd_okcells"] = nd_sum / n_ent
res["J_over_mse_nd"] = res["J"] / res["mse_nd_okcells"]
res["seconds"] = time.time() - t0
json.dump(res, open(os.path.join(out_dir, name + ".json"), "w"), indent=1)
print(json.dumps(res, indent=1))
