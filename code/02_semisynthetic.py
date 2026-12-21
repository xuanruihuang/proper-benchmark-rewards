"""Step 2 (secondary truth, prereg section 5): semi-synthetic data with exact truth p, two constructions.

  knn   : p = mean of 15-NN (incl. self) proportions in the 50-PC space of log CP10k (favours smoothing)
  gamma : p = Leiden-cluster pooled profile x per-cell, per-gene Gamma noise with gene-wise shape from
          within-cluster moments (observed variance of x/N minus the Poisson part); penalises smoothing
Counts are redrawn multinomially at each cell's original depth, then split 0.9/0.1 (seed 0).
Scored outputs: nd, magic, ttt, truth (= p), and the metric's analytic optimum E[log1p(s''X'')]
(its raw MSE equals criterion U2 evaluated at p_hat = p).
Usage: 02_semisynthetic.py <dataset> <knn|gamma>
"""
import os, sys, json, time
import numpy as np
import scipy.sparse as sp
import scanpy as sc
import anndata as ad
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
import methods as M

name, kind = sys.argv[1], sys.argv[2]
out_dir = os.path.join(opd.ROOT, "out", "semisynth"); os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.join(opd.ROOT, "tmp"), exist_ok=True)
rng = np.random.default_rng(0)
Xtr, Xte, _ = opd.load_platform_split(name)
C = (Xtr + Xte).tocsr()
C = C[np.asarray(C.sum(1)).ravel() > 0]
N = np.asarray(C.sum(1)).ravel().astype(float)
a = ad.AnnData(X=sp.csr_matrix(C, dtype=np.float32))
sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
sc.pp.highly_variable_genes(a, n_top_genes=2000)
sc.pp.pca(a, n_comps=50, mask_var="highly_variable", random_state=0)
Pobs = opd.dense(C) / N[:, None]
if kind == "knn":
    from sklearn.neighbors import NearestNeighbors
    E = a.obsm["X_pca"]
    idx = NearestNeighbors(n_neighbors=15).fit(E).kneighbors(E, return_distance=False)
    P = np.empty_like(Pobs)
    for i0 in range(0, len(P), 200):  # blockwise: Pobs[idx] for all cells at once is n x 15 x genes
        P[i0:i0 + 200] = Pobs[idx[i0:i0 + 200]].mean(1)
else:
    sc.pp.neighbors(a, n_neighbors=15, random_state=0)
    sc.tl.leiden(a, resolution=1.0, random_state=0, flavor="igraph", n_iterations=2, directed=False)
    cl = a.obs["leiden"].astype(int).values
    P = np.empty_like(Pobs)
    for c in np.unique(cl):
        ii = cl == c
        m = np.asarray(C[ii].sum(0)).ravel() / N[ii].sum()
        v_obs = Pobs[ii].var(0)
        v_pois = m * np.mean(1.0 / N[ii])
        cv2 = np.divide(np.maximum(v_obs - v_pois, 0), m ** 2, out=np.zeros_like(m), where=m > 0)
        shape = np.divide(1.0, cv2, out=np.full_like(m, np.inf), where=cv2 > 0)
        G = np.ones((ii.sum(), len(m)))
        fin = np.isfinite(shape)
        G[:, fin] = rng.gamma(shape[fin], 1.0 / shape[fin], size=(ii.sum(), fin.sum()))
        P[ii] = m[None, :] * G
    P /= P.sum(1, keepdims=True)
del Pobs
X = sp.vstack([sp.csr_matrix(rng.multinomial(int(n), p)) for n, p in zip(N, P)]).tocsr()
Xtr2, Xte2, keep = opd.resplit(X, 0.9, 0)
del X
P = P[:, keep]
Xtr_d = opd.dense(Xtr2); Xte_d = opd.dense(Xte2)
Nte = Xte_d.sum(1)
res = dict(dataset=name, kind=kind, shape=list(Xtr_d.shape))


def score(label, D):
    c = opd.criteria_percell(Xte_d, D, which=("raw", "u1", "u2"))
    r = {k: float(v.mean()) for k, v in c.items()}
    acc = 0.0
    for i0 in range(0, len(P), opd.BLOCK):
        Ph = opd._props(D[i0:i0 + opd.BLOCK])
        acc += float(((np.log1p(1e4 * Ph) - np.log1p(1e4 * P[i0:i0 + opd.BLOCK])) ** 2).sum())
    r["true_logmse"] = acc / P.size
    res[label] = r
    print(label, json.dumps(r), flush=True)


score("nd", Xtr_d)
score("perfect", Xte_d)
score("truth", P * 1e4)
s = np.divide(1e4, Nte, out=np.zeros_like(Nte), where=Nte > 0)
acc = 0.0
for i0 in range(0, len(P), opd.BLOCK):
    i1 = i0 + opd.BLOCK
    T = opd.expected_transform(P[i0:i1], Nte[i0:i1], s[i0:i1])
    acc += float(((opd.log_cp10k(Xte_d[i0:i1]) - T) ** 2).sum())
res["optimum_raw"] = acc / P.size
print("optimum_raw", res["optimum_raw"], flush=True)
t0 = time.time(); score("magic", M.magic_v1(Xtr_d.copy(), 0)); res["magic"]["seconds"] = time.time() - t0
t0 = time.time(); score("ttt", M.ttt(Xtr_d.copy(), 0)); res["ttt"]["seconds"] = time.time() - t0
json.dump(res, open(os.path.join(out_dir, "%s_%s.json" % (name, kind)), "w"), indent=1)
print("DONE", flush=True)
