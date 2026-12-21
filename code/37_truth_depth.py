"""Addendum nine (notes/openproblems_denoise_prereg_limits.md): does the finite depth of the truth proxy favour the
shrunk outputs? Same cells, thinning, split and methods as 14_downsample_truth.py with OPD_TRUTH=complement; the truth is
rebuilt from nested binomial thinnings of the complement molecules (fractions 0.25, 0.5, 1). UMI datasets only.
Writes out/truth_depth/<dataset>_T<T>_s<seed>.npz: per-cell error against each truth, one array per method.
Usage: 37_truth_depth.py <dataset> <T> <seed>
"""
import os, sys, time
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
import methods as M

MIN_DEPTH, MAX_CELLS, FRACS = 20_000, 5_000, (0.25, 0.5, 1.0)
METHODS = ["magic", "ttt", "evoduet", "aster", "tusoai", "simpletes", "magic_v11", "dca"]
name, T, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
assert name in ("hcla", "immune_cell_atlas", "mouse_pancreas_atlas", "tabula_sapiens", "tnbc_wu2021")
out_dir = os.path.join(opd.ROOT, "out", "truth_depth"); os.makedirs(out_dir, exist_ok=True)

Xtr0, Xte0, _ = opd.load_platform_split(name)
C = sp.csr_matrix(Xtr0 + Xte0)
elig = np.flatnonzero(np.asarray(C.sum(1)).ravel() >= MIN_DEPTH)
if len(elig) > MAX_CELLS:
    elig = np.sort(np.random.RandomState(0).choice(elig, MAX_CELLS, replace=False))
C = C[elig]
C = C[:, np.asarray((C > 0).sum(0)).ravel() > 0]
deep = np.asarray(C.sum(1)).ravel().astype(np.float64)
rs = np.random.RandomState(5000 + seed)
rows = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
S = sp.csr_matrix((rs.binomial(C.data.astype(np.int64), np.minimum(1.0, T / deep)[rows]), C.indices.copy(), C.indptr.copy()), shape=C.shape)
S.eliminate_zeros()
Xtr_s, _, keep = opd.resplit(S, 0.9, seed)
R = sp.csr_matrix(C - S); R.eliminate_zeros()
rt = np.random.RandomState(9000 + seed)
R50 = sp.csr_matrix((rt.binomial(R.data.astype(np.int64), 0.5), R.indices.copy(), R.indptr.copy()), shape=R.shape)
R25 = sp.csr_matrix((rt.binomial(R50.data.astype(np.int64), 0.5), R50.indices.copy(), R50.indptr.copy()), shape=R.shape)
truths = {0.25: R25, 0.5: R50, 1.0: R}
L, depth = {}, {}
for f, X in truths.items():
    depth[f] = float(np.median(np.asarray(X.sum(1)).ravel()))
    L[f] = np.log1p(1e4 * opd._props(opd.dense(X))[:, keep])
Xtr = opd.dense(Xtr_s)
res = {"truth_depth_%g" % f: depth[f] for f in FRACS}
print(name, T, seed, Xtr.shape, depth, flush=True)
for m in METHODS:
    t0 = time.time()
    D = M.magic_v1(Xtr.copy(), seed) if m == "magic" else M.METHODS[m](Xtr.copy(), seed)
    D = np.maximum(np.asarray(D, dtype=np.float64), 0.0)
    assert D.shape == Xtr.shape and np.isfinite(D).all(), m
    Lh = np.log1p(1e4 * opd._props(D))
    for f in FRACS:
        res["%s_%g" % (m, f)] = ((Lh - L[f]) ** 2).mean(1)
    print("%-10s %6.1fs" % (m, time.time() - t0), {f: round(float(res["%s_%g" % (m, f)].mean()), 5) for f in FRACS}, flush=True)
np.savez_compressed(os.path.join(out_dir, "%s_T%d_s%d.npz" % (name, T, seed)), **res)
print("DONE", flush=True)
