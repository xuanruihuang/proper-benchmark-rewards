"""Outputs that are not platform components (prereg addendum five), written as integrated.h5ad in out/<sid>/<rid>/,
then scored by `bi_pipeline.py score`.

  bi_outputs.py truth <sid>          truth PCA (data/<sid>/truth_pca.npy) and the truth outputs:
                                     truth_fe [feature,embedding], truth_e [embedding], truth_shrink{50,80,95},
                                     truth_bbsg (truth embedding + Station's batch-balanced graph built on it),
                                     truth_bin (truth kNN graph with binary weights)
  bi_outputs.py derived <sid>        from out/<sid>/{combat,harmonypy}/processed.h5ad (kept for this step):
                                     combat_e (ComBat's scored embedding alone), combat_shrink{50,80,95},
                                     harmonypy_shrink{50,80,95}, era_struct (ComBat PCA + BBKNN graph on it,
                                     ERA's BBKNN (TS) as described in its expert review; source code not public)
Prints "<rid> <types>" lines for the scoring queue.
"""
import sys, os, json, subprocess
import numpy as np, anndata as ad, scanpy as sc, scipy.sparse as sp

B = "/dev/shm/hxr_opd/bi"
STATION = "/data/hxr/openproblems_denoise/bi_src/station_sota_script.py"
LAMBDAS = (0.5, 0.8, 0.95)


def station_bbsg():
    src = open(STATION).read()
    head = src.split("# Main integration pipeline")[0]
    head = head.replace("## VIASH START", "").replace("## VIASH END", "")
    g = {}
    exec(compile(head, STATION, "exec"), g)
    return g["build_density_adaptive_bbsg"]


def base_uns(ds, mid):
    return {"dataset_id": ds.uns["dataset_id"], "normalization_id": ds.uns["normalization_id"], "method_id": mid}


def write(sid, rid, ds, obsm=None, layers=None, obsp=None, neighbors=None):
    o = f"{B}/out/{sid}/{rid}"; os.makedirs(o, exist_ok=True)
    if os.path.exists(f"{o}/processed.h5ad") or os.path.exists(f"{o}/scores.json"):
        return
    uns = base_uns(ds, rid)
    if neighbors is not None:
        uns["neighbors"] = neighbors
    out = ad.AnnData(obs=ds.obs[[]], var=ds.var[[]], obsm=obsm or {}, layers=layers or {}, obsp=obsp or {}, uns=uns)
    out.write_h5ad(f"{o}/integrated.h5ad", compression="gzip")


def leiden_clusters(X, conn=None, seed=0):
    a = ad.AnnData(np.zeros((X.shape[0], 1), dtype=np.float32))
    a.obsm["X"] = X
    if conn is None:
        sc.pp.neighbors(a, use_rep="X", random_state=seed)
    else:
        a.obsp["connectivities"] = conn
        a.uns["neighbors"] = {"connectivities_key": "connectivities", "params": {"method": "umap"}}
    sc.tl.leiden(a, resolution=0.5, random_state=seed, key_added="cl")
    return a.obs["cl"].astype(int).values


def shrink(X, cl, lam):
    Xs = X.astype(np.float64).copy()
    for c in np.unique(cl):
        m = cl == c
        mu = X[m].mean(0)
        Xs[m] = (1 - lam) * X[m] + lam * mu
    return Xs.astype(np.float32)


def truth(sid):
    d = f"{B}/data/{sid}"
    ds = ad.read_h5ad(f"{d}/dataset.h5ad")
    sol = ad.read_h5ad(f"{d}/solution.h5ad", backed="r")
    tr = ad.read_h5ad(f"{d}/truth_raw.h5ad")
    tr = tr[ds.obs_names, sol.var_names].copy()
    norm = sc.pp.normalize_total(tr, target_sum=10000, layer="counts", inplace=False)   # = platform log_cp
    tnorm = sc.pp.log1p(norm["X"])
    mask = sol.var["batch_hvg"].values.astype(bool)
    ncomp = ds.obsm["X_pca"].shape[1]
    X_pca = sc.pp.pca(tnorm, n_comps=ncomp, mask_var=mask, return_info=False)           # = process_dataset call
    X_pca = np.asarray(X_pca, dtype=np.float32)
    np.save(f"{d}/truth_pca.npy", X_pca)
    lines = []
    tc = tr[:, ds.var_names].layers["counts"]
    write(sid, "truth_fe", ds, obsm={"X_emb": X_pca}, layers={"corrected_counts": sp.csr_matrix(tc)})
    lines.append("truth_fe feature,embedding")
    write(sid, "truth_e", ds, obsm={"X_emb": X_pca}); lines.append("truth_e embedding")
    cl = leiden_clusters(X_pca)
    json.dump({"n_clusters_truth": int(len(np.unique(cl)))}, open(f"{d}/truth_clusters.json", "w"))
    for lam in LAMBDAS:
        rid = f"truth_shrink{int(lam * 100)}"
        write(sid, rid, ds, obsm={"X_emb": shrink(X_pca, cl, lam)}); lines.append(f"{rid} embedding")
    bbsg = station_bbsg()
    C, D = bbsg(X_pca.astype(np.float32), batches=np.asarray(ds.obs["batch"].astype("category").values),
                k_total=48, metric="cosine", delta=0.10, k_density=20, rng_seed=0)
    nb = {"connectivities_key": "connectivities", "distances_key": "distances",
          "params": {"n_neighbors": 48, "method": "custom_bbsg", "metric": "cosine"}}
    write(sid, "truth_bbsg", ds, obsm={"X_emb": X_pca}, obsp={"connectivities": C, "distances": D}, neighbors=nb)
    lines.append("truth_bbsg embedding")
    a = ad.AnnData(obs=ds.obs[[]]); a.obsm["X_emb"] = X_pca
    sc.pp.neighbors(a, use_rep="X_emb")                                                  # = platform transform
    Cb = a.obsp["connectivities"].copy(); Cb.data[:] = 1.0
    write(sid, "truth_bin", ds, obsm={"X_emb": X_pca},
          obsp={"connectivities": Cb, "distances": a.obsp["distances"]}, neighbors=dict(a.uns["neighbors"]))
    lines.append("truth_bin embedding")
    return lines


def derived(sid):
    import bbknn
    d = f"{B}/data/{sid}"
    ds = ad.read_h5ad(f"{d}/dataset.h5ad")
    lines = []
    for mid in ("combat", "harmonypy"):
        p = ad.read_h5ad(f"{B}/out/{sid}/{mid}/processed.h5ad")
        p = p[ds.obs_names].copy()
        X = np.asarray(p.obsm["X_emb"], dtype=np.float32)
        cl = leiden_clusters(X, conn=p.obsp["connectivities"])
        if mid == "combat":
            write(sid, "combat_e", ds, obsm={"X_emb": X}); lines.append("combat_e embedding")
            a = ad.AnnData(obs=ds.obs[["batch"]].copy()); a.obsm["X_pca"] = X
            bk = bbknn.bbknn(a, batch_key="batch", copy=True, annoy_n_trees=10, neighbors_within_batch=3)
            write(sid, "era_struct", ds, obsm={"X_emb": X},
                  obsp={"connectivities": bk.obsp["connectivities"], "distances": bk.obsp["distances"]},
                  neighbors=dict(bk.uns["neighbors"]))
            lines.append("era_struct embedding")
        for lam in LAMBDAS:
            rid = f"{mid}_shrink{int(lam * 100)}"
            write(sid, rid, ds, obsm={"X_emb": shrink(X, cl, lam)}); lines.append(f"{rid} embedding")
    return lines


if __name__ == "__main__":
    cmd, sid = sys.argv[1], sys.argv[2]
    lines = truth(sid) if cmd == "truth" else derived(sid)
    print("\n".join(lines))
