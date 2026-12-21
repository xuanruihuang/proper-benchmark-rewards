"""Truth-reference scores for one scored output (prereg addendum five). Only semi-synthetic data have them.
  U_emb   : mean over cells of |kNN_14(output X_emb) & kNN_14(truth PCA)| / 14   (exact Euclidean kNN)
  U_graph : mean over cells of Jaccard(neighbour set in the scored graph, kNN_14(truth PCA))
Supplementary (not preregistered): graph recall |graph nbrs & truth kNN| / 14, mean graph degree, and (added 12-09
before any result was read, because Jaccard depends on the graph's degree) U_graph_top14: the 14 graph neighbours
closest by the graph's own stored distances, overlap with truth kNN / 14 (degree-matched).
Adds U:emb, U:graph, U:graph_recall, U:graph_degree to out/<sid>/<rid>/scores.json.
Usage: bi_uscore.py <sid> <rid>
"""
import sys, json
import numpy as np, anndata as ad, scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

B = "/dev/shm/hxr_opd/bi"
K = 14


def knn_sets(X, k=K):
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(X)
    idx = nn.kneighbors(X, return_distance=False)
    out = []
    for i, row in enumerate(idx):
        r = [j for j in row if j != i][:k]
        out.append(set(r))
    return out


sid, rid = sys.argv[1], sys.argv[2]
d, o = f"{B}/data/{sid}", f"{B}/out/{sid}/{rid}"
ds = ad.read_h5ad(f"{d}/dataset.h5ad", backed="r")
names = ds.obs_names
T = np.load(f"{d}/truth_pca.npy")
p = ad.read_h5ad(f"{o}/processed.h5ad")
p = p[names].copy()
truth_sets = knn_sets(T)
res = {}
if "X_emb" in p.obsm:
    E = np.asarray(p.obsm["X_emb"], dtype=np.float64)
    es = knn_sets(E)
    res["U:emb"] = float(np.mean([len(a & b) / K for a, b in zip(es, truth_sets)]))
C = sp.csr_matrix(p.obsp["connectivities"])
Dm = sp.csr_matrix(p.obsp["distances"]) if "distances" in p.obsp else None
jac, rec, deg, top = [], [], [], []
for i in range(C.shape[0]):
    nb = set(C.indices[C.indptr[i]:C.indptr[i + 1]].tolist()) - {i}
    t = truth_sets[i]
    inter = len(nb & t)
    jac.append(inter / max(1, len(nb | t)))
    rec.append(inter / K)
    deg.append(len(nb))
    if Dm is not None:
        cand = [j for j in C.indices[C.indptr[i]:C.indptr[i + 1]] if j != i]
        dv = dict(zip(Dm.indices[Dm.indptr[i]:Dm.indptr[i + 1]], Dm.data[Dm.indptr[i]:Dm.indptr[i + 1]]))
        cand.sort(key=lambda j: dv.get(j, np.inf))
        top.append(len(set(cand[:K]) & t) / K)
res["U:graph"] = float(np.mean(jac))
res["U:graph_recall"] = float(np.mean(rec))
res["U:graph_degree"] = float(np.mean(deg))
if top:
    res["U:graph_top14"] = float(np.mean(top))
sf = f"{o}/scores.json"
s = json.load(open(sf))
s.update(res)
json.dump(s, open(sf, "w"), indent=1)
print(rid, res)
