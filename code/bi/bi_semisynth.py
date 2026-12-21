"""Semi-synthetic batch-integration data with a known truth (prereg addendum five).

From a rebuilt real dataset (data/<base>/solution.h5ad, all genes, raw counts) take the largest real batch, keep cell
types with >= 30 cells, subsample stratified by type to <= 12,000 cells, split into K=3 pseudo-batches (balanced or
imbalanced), and apply a known batch effect by gene- and batch-specific binomial thinning
    p_bg = min(1, e_b * s_bg),  s_bg = exp(N(0, sigma^2)),  e_b ~ U(0.5, 0.9).
Writes data/<sid>/raw.h5ad (perturbed counts) and data/<sid>/truth_raw.h5ad (original counts, same cells/genes/obs).
Usage: bi_semisynth.py <base> <sigma> <bal|imb> <seed> [ct]     sid = <base>_s<sigma*10>_<bal|imb>_<seed>[_ct]

Mode ct (second model, prereg L2, notes/openproblems_denoise_prereg_limits.md): cell-type-specific batch effects,
    p_bgt = min(1, e_b * s_bgt),  s_bgt = exp(N(0, sigma^2))  (one factor per batch, cell type and gene);
everything else identical (same random stream up to the factor draw, so the same cells, pseudo-batches and e_b as
the first model with the same seed). The factors are saved to data/<sid>/factors.npz for checking.
"""
import sys, os, json
import numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp

B = "/dev/shm/hxr_opd/bi"
K, NMAX, MIN_TYPE = 3, 12000, 30


def main(base, sigma, comp, seed, mode="gene"):
    sid = f"{base}_s{int(round(sigma * 10))}_{comp}_{seed}" + ("_ct" if mode == "ct" else "")
    d = f"{B}/data/{sid}"
    if os.path.exists(f"{d}/raw.h5ad") or os.path.exists(f"{d}/solution.h5ad"):
        print("exists", sid); return
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(1000 + seed)
    src = ad.read_h5ad(f"{B}/data/{base}/solution.h5ad")
    b0 = src.obs["batch"].value_counts().index[0]
    a = src[src.obs["batch"] == b0].copy()
    vc = a.obs["cell_type"].value_counts()
    a = a[a.obs["cell_type"].isin(vc[vc >= MIN_TYPE].index)].copy()
    # stratified subsample (proportional, at least MIN_TYPE per type)
    if a.n_obs > NMAX:
        vc = a.obs["cell_type"].value_counts()
        take = np.maximum(MIN_TYPE, np.floor(vc / vc.sum() * NMAX)).astype(int)
        idx = np.concatenate([rng.choice(np.where(a.obs["cell_type"].values == t)[0], size=min(n, vc[t]), replace=False)
                              for t, n in take.items()])
        a = a[np.sort(idx)].copy()
    types = a.obs["cell_type"].astype(str).values
    ut = np.array(sorted(set(types)))
    n = a.n_obs
    # pseudo-batches
    if comp == "bal":
        pb = rng.permutation(np.arange(n) % K)
        unique_type = None
    else:
        pi = rng.dirichlet(np.ones(K), size=len(ut))          # per type: share going to each batch
        sizes = pd.Series(types).value_counts()
        unique_type = sizes.index[len(sizes) // 2]             # a middle-sized type, present in one batch only
        pb = np.empty(n, dtype=int)
        for j, t in enumerate(ut):
            ii = np.where(types == t)[0]
            if t == unique_type:
                pb[ii] = rng.integers(K); continue
            pb[ii] = rng.choice(K, size=len(ii), p=pi[j])
        # guard: every batch needs cells; if one is tiny (<300), fall back to reassigning a random 300 cells to it
        for k in range(K):
            if (pb == k).sum() < 300:
                cand = np.where((pb != k) & (types != unique_type))[0]
                pb[rng.choice(cand, size=300, replace=False)] = k
    # batch effect by binomial thinning
    X = a.layers["counts"]
    X = sp.csr_matrix(X).astype(np.int64)
    G = X.shape[1]
    e = rng.uniform(0.5, 0.9, size=K)
    Y = X.tocoo(copy=True)
    if mode == "ct":
        ti = np.searchsorted(ut, types)                        # cell-type index of each cell (ut is sorted)
        s = np.exp(rng.normal(0.0, sigma, size=(K, len(ut), G)))
        P = np.minimum(1.0, e[:, None, None] * s)
        p_ent = P[pb[Y.row], ti[Y.row], Y.col]
    else:
        s = np.exp(rng.normal(0.0, sigma, size=(K, G)))
        P = np.minimum(1.0, e[:, None] * s)
        p_ent = P[pb[Y.row], Y.col]
    Y.data = rng.binomial(Y.data, p_ent)
    Y = sp.csr_matrix(Y); Y.eliminate_zeros()
    # loader filters on the perturbed data: cells with >= 50 genes, genes in >= 5 cells; apply the same to both
    keep_c = np.asarray((Y > 0).sum(1)).ravel() >= 50
    keep_g = np.asarray((Y[keep_c] > 0).sum(0)).ravel() >= 5
    Y = Y[keep_c][:, keep_g]; X = X[keep_c][:, keep_g]
    obs = pd.DataFrame(index=a.obs_names[keep_c].astype(str))
    obs["cell_type"] = pd.Categorical(types[keep_c])
    obs["batch"] = pd.Categorical([f"pb{k}" for k in pb[keep_c]])
    var = a.var.loc[keep_g, [c for c in ("feature_id", "feature_name") if c in a.var.columns]].copy()
    uns = {k: src.uns[k] for k in ("dataset_name", "dataset_url", "dataset_reference", "dataset_summary",
                                     "dataset_description", "dataset_organism") if k in src.uns}
    uns["dataset_id"] = f"semisynth/{sid}"
    for out, M in (("raw", Y), ("truth_raw", X)):
        o = ad.AnnData(obs=obs.copy(), var=var.copy(), uns=dict(uns), layers={"counts": sp.csr_matrix(M.astype(np.float32))})
        o.write_h5ad(f"{d}/{out}.h5ad", compression="gzip")
    info = dict(sid=sid, base=base, real_batch=str(b0), sigma=sigma, comp=comp, seed=seed, n_cells=int(keep_c.sum()),
                n_genes=int(keep_g.sum()), e=e.tolist(), unique_type=unique_type,
                batch_sizes={f"pb{k}": int((pb[keep_c] == k).sum()) for k in range(K)},
                n_types=int(len(set(types[keep_c]))),
                frac_molecules_kept=float(Y.sum() / X.sum()))
    info["mode"] = mode
    json.dump(info, open(f"{d}/semisynth.json", "w"), indent=1)
    np.savez_compressed(f"{d}/factors.npz", s=s[..., keep_g].astype(np.float32), e=e, types=ut,
                        genes=var.index.values.astype(str))
    print(json.dumps(info))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else "gene")
