"""E5 (notes/openproblems_denoise_icml_plan.md): ground truth independent of MCV, from deeply sequenced cells.

For one (dataset, target depth T, seed):
  cells   full-length datasets (allen_brain_atlas, mouse_hspc_nestorowa2016): all cells; UMI datasets: cells with
          >= 20,000 molecules (train + test of the platform split); at least 300 cells or the dataset is skipped;
          at most 5,000, drawn at random (RandomState(0)).
  truth   p = deep counts / deep total (genes expressed at least once in the selected cells)
  sample  entry-wise binomial thinning at rate T / depth (RandomState(5000 + seed)), then the platform's molecular
          split at 0.9 (opd.resplit, seed); genes with zero training sum dropped (from p as well)
  methods every method of methods.py plus nd, MAGIC + depth map, and the truth itself as an output (D = p x train depth)
  scores  per cell: platform metric (raw), U1, U2 against the test molecules; truth error (i) mean over genes of
          (log1p(1e4 p_hat) - log1p(1e4 p))^2; (ii) Poisson KL at the sampled depth N (train + test):
          lambda = N p, lambda_hat = N p_hat, mean of lambda_hat - lambda + lambda log(lambda / lambda_hat)
          (lambda_hat floored at 1e-12; 0 log 0 = 0)
  E6(ii)  gene-gene correlation recovery: 500 genes with the largest variance of log1p(1e4 p) across cells;
          Spearman between the upper triangles of the Pearson gene-gene correlation matrices of
          log1p(1e4 p_hat) and of log1p(1e4 p)
Writes out/truth/<dataset>_T<T>_s<seed>/<method>.npz and meta.json. Methods already written are skipped.
Usage: 14_downsample_truth.py <dataset> <T> <seed> [method,...]

OPD_TRUTH=complement (L5 of notes/openproblems_denoise_prereg_limits.md; default "deep" = the behaviour above):
the truth is built from the molecules NOT used in the input, R = C - S (the complement of the thinning), p = R / R
total over the same genes (normalised over the selected-cell genes, then restricted to the kept genes, exactly as the
deep truth). Cells, thinning, split and methods are unchanged (same random streams), so every method's input is
identical to the default run. Each output also stores truth_mse_deep / truth_kl_deep (errors against the deep truth)
for a within-run comparison. Writes out/truth_complement/<dataset>_T<T>_s<seed>/.
"""
import os, sys, json, time, traceback
import numpy as np
import scipy.sparse as sp
import scipy.stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
import methods as M

FULL_LENGTH = ("allen_brain_atlas", "mouse_hspc_nestorowa2016")
MIN_DEPTH, MIN_CELLS, MAX_CELLS = 20_000, 300, 5_000
name, T, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
only = sys.argv[4].split(",") if len(sys.argv) > 4 else None
TRUTH = os.environ.get("OPD_TRUTH", "deep")
assert TRUTH in ("deep", "complement"), TRUTH
COMP = TRUTH == "complement"
out_dir = os.path.join(opd.ROOT, "out", "truth_complement" if COMP else "truth", "%s_T%d_s%d" % (name, T, seed))
os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.join(opd.ROOT, "tmp"), exist_ok=True)

ALL = ["truth", "truth_dm", "nd", "magic", "magic_dm_sink", "magic_v11", "knn", "alra", "dca", "cellmapper", "ttt", "ttt_mse",
       "evoduet", "simpletes", "pr39", "aster", "tusoai"]
todo = [m for m in ALL if (only is None or m in only) and not os.path.exists(os.path.join(out_dir, m + ".npz"))]
if not todo:
    print("all outputs exist"); sys.exit(0)

# ---- deep cells and truth
Xtr0, Xte0, _ = opd.load_platform_split(name)
C = sp.csr_matrix(Xtr0 + Xte0)
depth = np.asarray(C.sum(1)).ravel()
elig = np.arange(C.shape[0]) if name in FULL_LENGTH else np.flatnonzero(depth >= MIN_DEPTH)
if len(elig) < MIN_CELLS:
    json.dump(dict(dataset=name, skipped=True, n_eligible=int(len(elig))), open(os.path.join(out_dir, "meta.json"), "w"))
    print("skip", name, "eligible cells", len(elig)); sys.exit(0)
if len(elig) > MAX_CELLS:
    elig = np.sort(np.random.RandomState(0).choice(elig, MAX_CELLS, replace=False))
C = C[elig]
gk = np.asarray((C > 0).sum(0)).ravel() > 0
C = C[:, gk]
deep_depth = np.asarray(C.sum(1)).ravel().astype(np.float64)
P = opd._props(opd.dense(C))

# ---- downsample to T, then the platform split
rs = np.random.RandomState(5000 + seed)
rate = np.minimum(1.0, T / deep_depth)
rows = np.repeat(np.arange(C.shape[0]), np.diff(C.indptr))
S = sp.csr_matrix((rs.binomial(C.data.astype(np.int64), rate[rows]), C.indices.copy(), C.indptr.copy()), shape=C.shape)
S.eliminate_zeros()
Xtr_s, Xte_s, keep = opd.resplit(S, 0.9, seed)
P = P[:, keep]
extra = {}
if COMP:
    # complement: the molecules of the deep cell not drawn into S. S <= C entry-wise and S + R = C, so every
    # molecule is in exactly one of input (S = train + test) and truth (R).
    R = sp.csr_matrix(C - S)
    R.eliminate_zeros()
    assert R.nnz == 0 or R.data.min() > 0, "negative complement"
    assert (S + R - C).count_nonzero() == 0, "S + R != C"
    assert (Xtr_s + Xte_s - S[:, keep]).count_nonzero() == 0, "input != S"
    comp_depth = np.asarray(R.sum(1)).ravel().astype(np.float64)
    assert comp_depth.min() > 0, "a cell has no complement molecules"
    Pc = opd._props(opd.dense(R))
    assert np.allclose(Pc.sum(1), 1.0), "complement truth does not sum to 1"
    P_deep, P = P, Pc[:, keep]
    del Pc
    extra = dict(truth="complement", comp_depth_median=float(np.median(comp_depth)), comp_depth_min=float(comp_depth.min()),
                 comp_mass_kept_median=float(np.median(P.sum(1))), comp_mass_kept_min=float(P.sum(1).min()),
                 deep_mass_kept_median=float(np.median(P_deep.sum(1))))
    Ltrue_deep = np.log1p(1e4 * P_deep)
Xtr = opd.dense(Xtr_s)
Ntr = Xtr.sum(1)
Nsamp = np.asarray(S.sum(1)).ravel().astype(np.float64)
Ltrue = np.log1p(1e4 * P)
hv = np.argsort(-Ltrue.var(0))[:500]
Ctrue = np.corrcoef(Ltrue[:, hv].T)
iu = np.triu_indices(len(hv), 1)
meta = dict(dataset=name, T=T, seed=seed, n_cells=int(P.shape[0]), n_genes=int(P.shape[1]),
            deep_depth_median=float(np.median(deep_depth)), sampled_depth_median=float(np.median(Nsamp)),
            train_depth_median=float(np.median(Ntr)), full_length=name in FULL_LENGTH, **extra)
json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
print(meta, flush=True)


def score(label, D, secs):
    D = np.maximum(np.asarray(D, dtype=np.float64), 0.0)
    assert D.shape == Xtr.shape and np.isfinite(D).all(), label
    res = dict(seconds=secs)
    res.update({k: v for k, v in opd.criteria_percell(Xte_s, D, which=("raw", "u1", "u2")).items()})
    Ph = opd._props(D)
    res["truth_mse"] = ((np.log1p(1e4 * Ph) - Ltrue) ** 2).mean(1)
    lam, lamh = Nsamp[:, None] * P, np.maximum(Nsamp[:, None] * Ph, 1e-12)
    kl = lamh - lam + np.where(lam > 0, lam * np.log(np.where(lam > 0, lam, 1.0) / lamh), 0.0)
    res["truth_kl"] = kl.mean(1)
    if COMP:  # the same errors against the deep truth, for a within-run comparison
        res["truth_mse_deep"] = ((np.log1p(1e4 * Ph) - Ltrue_deep) ** 2).mean(1)
        lam = Nsamp[:, None] * P_deep
        kl = lamh - lam + np.where(lam > 0, lam * np.log(np.where(lam > 0, lam, 1.0) / lamh), 0.0)
        res["truth_kl_deep"] = kl.mean(1)
    del lam, lamh, kl
    Lh =np.log1p(1e4 * Ph[:, hv])
    with np.errstate(invalid="ignore", divide="ignore"):
        Ch = np.corrcoef(Lh.T)
    ok = np.isfinite(Ch[iu])
    res["genecorr_spearman"] = float(scipy.stats.spearmanr(Ch[iu][ok], Ctrue[iu][ok]).correlation) if ok.any() else np.nan
    np.savez_compressed(os.path.join(out_dir, label + ".npz"), **res)
    print("%-14s %6.1fs raw %.5f u1 %.5f u2 %.5f truth_mse %.5f truth_kl %.5f genecorr %.3f" % (
        label, secs, res["raw"].mean(), res["u1"].mean(), res["u2"].mean(), res["truth_mse"].mean(),
        res["truth_kl"].mean(), res["genecorr_spearman"]), flush=True)


if "truth" in todo:
    score("truth", P * Ntr[:, None], 0.0)
if "truth_dm" in todo:  # the truth passed through the zero-parameter depth map (Proposition 1 at the metric level)
    score("truth_dm", opd.depth_map(P * Ntr[:, None], Ntr * 0.1 / 0.9, sink=True), 0.0)
if "nd" in todo:
    score("nd", Xtr, 0.0)
need_magic = any(m in todo for m in ("magic", "magic_dm_sink"))
if need_magic:
    t0 = time.time(); Dm = M.magic_v1(Xtr.copy(), seed); tm = time.time() - t0
    if "magic" in todo:
        score("magic", Dm, tm)
    if "magic_dm_sink" in todo:
        t0 = time.time(); V = opd.depth_map(Dm, Ntr * 0.1 / 0.9, sink=True); score("magic_dm_sink", V, time.time() - t0)
    del Dm
for m in ALL:
    if m in ("truth", "truth_dm", "nd", "magic", "magic_dm_sink") or m not in todo:
        continue
    try:
        t0 = time.time()
        D = M.METHODS[m](Xtr.copy(), seed)
        score(m, D, time.time() - t0)
    except Exception as e:
        print("FAILED", m, repr(e), flush=True)
        open(os.path.join(out_dir, m + ".failed"), "w").write(traceback.format_exc())
print("DONE", name, T, seed, flush=True)
