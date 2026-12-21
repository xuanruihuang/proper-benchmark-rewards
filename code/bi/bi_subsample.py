"""Stratified (batch x cell type) subsample of a processed real data set, exactly as ERA's evaluation notebook does
(`subsample_adata`: proportional allocation, seed 42, applied to the already processed dataset/solution files, so the
platform's HVGs, PCA and kNN from the full data are kept). Writes data/<ds>_sub<n/1000>k/{dataset,solution}.h5ad.
Usage: bi_subsample.py <ds> <n_max>
"""
import sys, os
import numpy as np, anndata as ad

B = "/dev/shm/hxr_opd/bi"
ds, nmax = sys.argv[1], int(sys.argv[2])
out = f"{B}/data/{ds}_sub{nmax // 1000}k"; os.makedirs(out, exist_ok=True)
sol = ad.read_h5ad(f"{B}/data/{ds}/solution.h5ad")
np.random.seed(42)
obs = sol.obs[["batch", "cell_type"]].copy(); obs["i"] = np.arange(sol.n_obs)
g = obs.groupby(["batch", "cell_type"], observed=True).size()
size = (g / sol.n_obs * nmax).astype(int)
rem = nmax - size.sum()
for k in (g / sol.n_obs).sort_values(ascending=False).index:
    if rem == 0: break
    if rem > 0: size[k] += 1; rem -= 1
idx = []
for (b, t), n in size.items():
    ii = obs[(obs.batch == b) & (obs.cell_type == t)]["i"].values
    if n > 0: idx.extend(np.random.choice(ii, size=n, replace=False))
idx = np.sort(idx)
names = sol.obs_names[idx]
for f in ("solution", "dataset"):
    a = sol if f == "solution" else ad.read_h5ad(f"{B}/data/{ds}/dataset.h5ad")
    s = a[names].copy()
    s.uns["dataset_id"] = f"{a.uns['dataset_id']}_sub{nmax // 1000}k"
    for k in [k for k in s.obs.columns if s.obs[k].dtype.name == "category"]:
        s.obs[k] = s.obs[k].cat.remove_unused_categories()
    s.write_h5ad(f"{out}/{f}.h5ad", compression="gzip")
    print(f, s.shape)
