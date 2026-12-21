"""Core library for the Open Problems denoising study (formal run; see notes/openproblems_denoise_prereg.md).

Platform code replicated (task_denoising @ 6233222758328ceea11651cc6f3aeb11fe3ae396):
  src/data_processors/process_dataset/script.py   molecular split, train_frac, drop genes with zero train sum
  src/metrics/mse/script.py                        log1p(CP10k) MSE  ("raw" metric)
  src/metrics/poisson/script.py                    Poisson with reversed arguments (kept only to reproduce)
Unbiased criteria (pre-registered):
  U1  count-scale MCV Poisson: per cell lambda = N'' * p_hat, mean(lambda - X'' log(lambda + 1e-6))
  U2  depth-converted log-MSE: MSE(log1p(s'' X''), E[log1p(s'' Y)]), Y ~ Binomial(N'', p_hat), s'' = 1e4/N''
  U2b Batson's original transform (no CP10k): MSE(log1p(X''), E[log1p(Y)])
"""
import os
import numpy as np
import scipy.sparse as sp
import scipy.stats
from scipy.special import gammaln
import anndata as ad

ROOT = os.environ.get("OPD_ROOT", "/data/hxr/openproblems_denoise")
DATA = os.path.join(ROOT, "data")

DATASETS = [
    "dkd", "gtex_v9", "hcla", "hypomap", "immune_cell_atlas", "mouse_pancreas_atlas", "tabula_sapiens",
    "allen_brain_atlas", "cengen", "immune_cells", "mouse_blood_olsson_labelled", "mouse_hspc_nestorowa2016",
    "pancreas", "tenx_1k_pbmc", "tenx_5k_pbmc", "tnbc_wu2021", "zebrafish",
]


# ------------------------------------------------------------------ data
def load_platform_split(name):
    """Platform's own split (seed 0, train_frac 0.9) as CSR int matrices."""
    tr = ad.read_h5ad(os.path.join(DATA, name, "train.h5ad"))
    te = ad.read_h5ad(os.path.join(DATA, name, "test.h5ad"))
    Xtr = sp.csr_matrix(tr.layers["counts"]).astype(np.int64)
    Xte = sp.csr_matrix(te.layers["counts"]).astype(np.int64)
    return Xtr, Xte, dict(te.uns)


def resplit(counts, train_frac, seed):
    """Platform process_dataset logic on a CSR count matrix: binomial split of every entry,
    then drop genes with zero training sum. Returns (Xtr, Xte, keep)."""
    rs = np.random.RandomState(seed)
    counts = sp.csr_matrix(counts)
    tr_data = rs.binomial(counts.data, train_frac)
    te_data = counts.data - tr_data
    # copies of indices/indptr: eliminate_zeros works in place and must not touch the other matrix
    Xtr = sp.csr_matrix((tr_data, counts.indices.copy(), counts.indptr.copy()), shape=counts.shape)
    Xte = sp.csr_matrix((te_data, counts.indices.copy(), counts.indptr.copy()), shape=counts.shape)
    Xtr.eliminate_zeros(); Xte.eliminate_zeros()
    keep = np.asarray(Xtr.sum(0)).ravel() > 0
    return Xtr[:, keep], Xte[:, keep], keep


def v1_split(name, train_frac, seed):
    """openproblems v1.0.0 tasks/denoising/datasets/utils.split_data on data_v1/<name>/counts.npz (10_v1_data.py):
    dense integer matrix, molecular_cross_validation.util.split_molecules(X, train_frac, 0.0, RandomState(seed)),
    whose first binomial draw fixes the split (the second has p = 1), then drop genes with zero training sum.
    v1.0.0 hard-codes 0.9 inside split_data; other fractions use the same draw with train_frac."""
    X = sp.load_npz(os.path.join(ROOT, "data_v1", name, "counts.npz"))
    X = np.asarray(X.todense(), dtype=np.int64)
    rs = np.random.RandomState(seed)
    Xtr = rs.binomial(X, train_frac)
    Xte = X - Xtr
    keep = Xtr.sum(0) > 0
    return sp.csr_matrix(Xtr[:, keep]), sp.csr_matrix(Xte[:, keep])


def get_split(name, train_frac, seed):
    """seed 0 & train_frac 0.9 -> the platform's files; otherwise re-split counts = train + test.
    Names ending in _v1 are the openproblems v1.0.0 datasets of the AI papers (v1_split)."""
    if name.endswith("_v1"):
        return v1_split(name, train_frac, seed)
    Xtr, Xte, uns = load_platform_split(name)
    if train_frac == 0.9 and seed == 0:
        return Xtr, Xte
    Xtr2, Xte2, _ = resplit(Xtr + Xte, train_frac, seed)
    return Xtr2, Xte2


def thin(X, frac, seed):
    """Binomial thinning of a CSR count matrix (independent of the complement)."""
    rs = np.random.RandomState(seed)
    X = sp.csr_matrix(X)
    d = rs.binomial(X.data, frac)
    Y = sp.csr_matrix((d, X.indices.copy(), X.indptr.copy()), shape=X.shape)
    Y.eliminate_zeros()
    return Y


def dense(X, dtype=np.float64):
    return np.asarray(X.todense(), dtype=dtype) if sp.issparse(X) else np.asarray(X, dtype=dtype)


# ------------------------------------------------------------------ Poisson / binomial expectations
MU_EXACT = 400.0  # above this mean, use the second-order delta approximation (error < 1e-6 in log units)


def _grid_expect_log1p(n, pmax, s, n_grid=1500, binomial=True):
    """Return (grid of p, E[log1p(s Y)]) with Y ~ Binomial(n, p) (or Poisson(n p)).
    Exact sums for means <= MU_EXACT; delta method (with the third-order term) above."""
    top = max(pmax, 1e-9) * 1.0001
    if binomial:
        top = min(top, 1.0)
    grid = np.concatenate([[0.0], np.geomspace(1e-10, top, n_grid)])
    mu = n * grid
    fv = np.empty_like(grid)
    lo = mu <= MU_EXACT
    if lo.any():
        mmax = mu[lo].max()
        K = int(mmax + 12 * np.sqrt(mmax) + 30)
        if binomial:
            K = min(K, int(n))
        k = np.arange(K + 1)
        g = grid[lo][:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            if binomial:
                lc = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
                lp = lc[None, :] + k[None, :] * np.log(g) + (n - k)[None, :] * np.log1p(-g)
            else:
                lp = -gammaln(k + 1)[None, :] + k[None, :] * np.log(n * g) - n * g
            pmf = np.exp(lp)
        pmf[0, :] = 0.0; pmf[0, 0] = 1.0  # p = 0 row
        if binomial:
            one = g[:, 0] >= 1.0  # p = 1: Y = n surely (log1p(-1) = -inf gives 0*inf = nan otherwise)
            if one.any():
                pmf[one, :] = 0.0
                if n <= K:
                    pmf[one, n] = 1.0
        assert np.isfinite(pmf).all()
        fv[lo] = pmf @ np.log1p(s * k)
    hi = ~lo
    if hi.any():
        m = mu[hi]
        var = m * (1 - grid[hi]) if binomial else m
        a = 1.0 + s * m
        # E f(Y) ~ f(m) + f''(m) var/2 + f'''(m) mu3/6, f = log1p(s y); mu3 = var*(1-2p) (binomial) or m (Poisson)
        mu3 = var * (1 - 2 * grid[hi]) if binomial else m
        fv[hi] = np.log(a) - (s ** 2) * var / (2 * a ** 2) + (s ** 3) * mu3 / (3 * a ** 3)
    return grid, fv


_CACHE = {}


def expected_transform(P, N, scale, binomial=True, n_grid=1500):
    """E[log1p(scale_i * Y_ig)], Y_ig ~ Binomial(N_i, P_ig). P: cells x genes proportions.
    Binomial: one table per (N, scale) on the full range p in [0, 1], cached and reused across methods.
    Poisson (depth map only): table up to the row maximum."""
    P = np.asarray(P, dtype=np.float64)
    out = np.empty_like(P)
    for i in range(P.shape[0]):
        n = int(N[i]); s = float(scale[i])
        if n <= 0:
            out[i] = 0.0; continue
        if binomial:
            key = (n, s)
            if key not in _CACHE:
                if len(_CACHE) > 20000:
                    _CACHE.clear()
                _CACHE[key] = _grid_expect_log1p(n, 1.0, s, n_grid, True)
            grid, fv = _CACHE[key]
        else:
            grid, fv = _grid_expect_log1p(n, P[i].max(), s, n_grid, False)
        out[i] = np.interp(P[i], grid, fv)
    return out


# ------------------------------------------------------------------ criteria
def _props(D):
    D = np.asarray(D, dtype=np.float64)
    rs = D.sum(1, keepdims=True)
    return np.divide(D, rs, out=np.zeros_like(D), where=rs > 0)


def log_cp10k(X):
    """scanpy normalize_total(target_sum=1e4) + log1p (rows with zero total stay zero)."""
    X = np.asarray(X, dtype=np.float64)
    return np.log1p(1e4 * _props(X))


BLOCK = 500  # cells per block: every criterion is a per-cell mean, so blocks give identical numbers


def _rows(X, i0, i1):
    return dense(X[i0:i1])


def criteria_percell(Xte, D, which=("raw", "u1", "u2", "u2b")):
    """Per-cell mean of each criterion (average over genes), computed in blocks of cells (memory).
    The platform's MSE equals the mean of the per-cell 'raw' values (equal gene count per cell).
    Xte may be sparse or dense; D dense."""
    n = D.shape[0]
    out = {k: np.empty(n) for k in which}
    for i0 in range(0, n, BLOCK):
        i1 = min(n, i0 + BLOCK)
        X = _rows(Xte, i0, i1)
        N = X.sum(1)
        P = _props(D[i0:i1])
        if "raw" in which:
            out["raw"][i0:i1] = ((log_cp10k(X) - np.log1p(1e4 * P)) ** 2).mean(1)
        if "u1" in which:
            lam = P * N[:, None]
            out["u1"][i0:i1] = (lam - X * np.log(lam + 1e-6)).mean(1)
        if "u2" in which:
            sc = np.divide(1e4, N, out=np.zeros_like(N), where=N > 0)
            T = expected_transform(P, N, sc)
            out["u2"][i0:i1] = ((np.log1p(sc[:, None] * X) - T) ** 2).mean(1)
        if "u2b" in which:
            T = expected_transform(P, N, np.ones_like(N))
            out["u2b"][i0:i1] = ((np.log1p(X) - T) ** 2).mean(1)
    return out


def platform_poisson_reversed(Xtr_sum, Xte, D):
    """task_denoising metrics/poisson (reversed arguments), for reproduction only (blockwise)."""
    tot = Xte.sum()
    n, g = D.shape
    acc = 0.0
    for i0 in range(0, n, BLOCK):
        i1 = min(n, i0 + BLOCK)
        X = _rows(Xte, i0, i1)
        Dsc = np.asarray(D[i0:i1], dtype=np.float64) * tot / Xtr_sum
        acc += float((X - Dsc * np.log(X + 1e-6)).sum())
    return acc / (n * g)


def raw_by_bin(Xte, D, lam_ref, edges):
    """Sum of squared raw-metric error per bin of a reference test-depth rate lam_ref (blockwise)."""
    n = D.shape[0]
    acc = np.zeros(len(edges) + 1)
    for i0 in range(0, n, BLOCK):
        i1 = min(n, i0 + BLOCK)
        err = (log_cp10k(_rows(Xte, i0, i1)) - np.log1p(1e4 * _props(D[i0:i1]))) ** 2
        b = np.digitize(lam_ref[i0:i1], edges)
        acc += np.bincount(b.ravel(), weights=err.ravel(), minlength=len(edges) + 1)
    return acc


# ------------------------------------------------------------------ depth map (zero-parameter)
def depth_map(D, N_test_hat, sink=True):
    """Map a count-scale estimate to E[log1p(s'' X'')] at the (estimated) test depth (Poisson, as in the probe).
    sink=True puts the CP10k deficit on each cell's top gene so the metric's renormalisation leaves the
    target unchanged; sink=False returns expm1(target) and lets the metric renormalise."""
    D = np.asarray(D)
    N = np.asarray(N_test_hat, dtype=np.float64)
    V = np.empty(D.shape, dtype=np.float64)
    for i0 in range(0, D.shape[0], BLOCK):
        i1 = min(D.shape[0], i0 + BLOCK)
        P = _props(D[i0:i1])
        T = expected_transform(P, N[i0:i1], 1e4 / np.maximum(N[i0:i1], 1e-9), binomial=False)
        Vb = np.expm1(T)
        if sink:
            deficit = 1e4 - Vb.sum(1)
            deficit[D[i0:i1].sum(1) <= 0] = 0.0
            j = np.argmax(T, 1)
            Vb[np.arange(Vb.shape[0]), j] += np.maximum(deficit, 0.0)
        V[i0:i1] = Vb
    return V
