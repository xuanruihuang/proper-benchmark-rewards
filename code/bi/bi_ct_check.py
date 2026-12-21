"""Process check for the semi-synthetic generator (prereg L2). For one data set:
  - truth unchanged: truth_raw counts equal the base data set's counts for the same cells and genes;
  - Y <= X entrywise (thinning only);
  - the applied effect is what was drawn: per (batch, cell type, gene) with enough molecules, the observed kept
    fraction sum(Y)/sum(X) against p = min(1, e_b * s) (Pearson r of the logs);
  - cell-type specificity: within a batch, correlation across genes of the log kept fraction between two cell types
    (median over type pairs). Gene-level model: high; cell-type-specific model: near 0.
Usage: bi_ct_check.py <sid>
"""
import sys, json, itertools
import numpy as np, anndata as ad, scipy.sparse as sp

B = "/dev/shm/hxr_opd/bi"
sid = sys.argv[1]
d = f"{B}/data/{sid}"
info = json.load(open(f"{d}/semisynth.json"))
Y = ad.read_h5ad(f"{d}/raw.h5ad"); X = ad.read_h5ad(f"{d}/truth_raw.h5ad")
f = np.load(f"{d}/factors.npz", allow_pickle=True)
src = ad.read_h5ad(f"{B}/data/{info['base']}/solution.h5ad")
S = src[Y.obs_names.values, :].copy(); del src
gi = S.var_names.get_indexer(Y.var_names)
base_counts = sp.csr_matrix(S.layers["counts"])[:, gi]
Xc, Yc = sp.csr_matrix(X.layers["counts"]), sp.csr_matrix(Y.layers["counts"])
res = dict(sid=sid, mode=info.get("mode"), truth_equals_base=bool((abs(Xc - base_counts)).sum() == 0),
           types_equal=bool((X.obs["cell_type"].astype(str).values == S.obs["cell_type"].astype(str).values).all()),
           y_le_x=bool(((Xc - Yc).data >= 0).all() and (Xc - Yc).min() >= 0))
types = Y.obs["cell_type"].astype(str).values; batch = Y.obs["batch"].astype(str).values
ut = list(f["types"]); e = f["e"]; s = f["s"]
lr_obs, lr_exp, per = [], [], {}
for b in sorted(set(batch)):
    k = int(b[2:])
    for t in sorted(set(types)):
        m = (batch == b) & (types == t)
        if m.sum() < 100:
            continue
        xs = np.asarray(Xc[m].sum(0)).ravel(); ys = np.asarray(Yc[m].sum(0)).ravel()
        g = xs >= 200
        r = ys[g] / xs[g]
        sv = s[k, ut.index(t)] if s.ndim == 3 else s[k]
        p = np.minimum(1.0, e[k] * sv[g])
        ok = r > 0
        lr_obs.append(np.log(r[ok])); lr_exp.append(np.log(p[ok]))
        full = np.full(len(xs), np.nan); full[g] = r
        per[(b, t)] = full
res["r_log_observed_vs_drawn"] = float(np.corrcoef(np.concatenate(lr_obs), np.concatenate(lr_exp))[0, 1])
cc = []
for b in sorted(set(batch)):
    keys = [kt for kt in per if kt[0] == b]
    for (k1, k2) in itertools.combinations(keys, 2):
        a1, a2 = per[k1], per[k2]
        ok = np.isfinite(a1) & np.isfinite(a2) & (a1 > 0) & (a2 > 0)
        if ok.sum() >= 50:
            cc.append(np.corrcoef(np.log(a1[ok]), np.log(a2[ok]))[0, 1])
res["cross_type_corr_median"] = float(np.median(cc)) if cc else None
res["n_type_pairs"] = len(cc)
res["frac_molecules_kept"] = info["frac_molecules_kept"]
res["n_cells"], res["n_genes"], res["unique_type"] = info["n_cells"], info["n_genes"], info["unique_type"]
print(json.dumps(res))
