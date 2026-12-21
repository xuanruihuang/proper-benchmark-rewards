"""E7a (notes/openproblems_denoise_icml_plan.md): same search, different reward.

Program family (the components that appear in the TTT-Discover program, around the MAGIC seed code that every AI
paper starts from):
    transform in {sqrt, anscombe, log1p, none}  ->  library-size normalisation (rescale 1, as MAGIC v1.0.0's
    reversed normalisation)  ->  graphtools graph (n_pca 100, knn k in 3..15, knn_max 3k, decay 1)  ->  t diffusion
    steps (1..6) on the PCA representation, inverse PCA  ->  inverse transform, times library size  ->  exponent
    shrinkage gamma in [0.5, 2.5] (proportions to the power gamma, renormalised)  ->  mix the proportions with the
    raw counts' proportions, alpha in [0, 1]  ->  back to the diffusion output's row scale.
(sqrt, 5, 3, 1, 0) reproduces MAGIC v1.0.0 (checked at start). Every criterion here compares proportions, so a global
scale parameter would have no effect and is not part of the family.

Search: scipy differential_evolution (integrality for transform, k, t; popsize 8 x 5 parameters, maxiter 9 ->
640 evaluations: scipy rounds the Sobol population of 40 up to 64, x 10 generations; polish off; seed = run seed). Reward computed as in the AI papers: pancreas_v1 split with seed 42
(the split TTT-Discover's reward uses), train on the training molecules, score on the test molecules, under
TTT-Discover's validity constraint (reversed Poisson not below the perfect control's, and normalised >= 0.97;
violation -> penalty 1e3). Rewards:
    R0  platform metric (log1p CP10k MSE, no rescaling)   = the AI papers' reward (1 / MSE)
    R1  U1 (count-scale MCV Poisson)
    R2  U2 (rescaled log-MSE)
Writes out/e7/<reward>_s<seed>.json: best parameters, best value, every evaluation (params, R0, R1, R2,
reversed Poisson), so all three criteria are known along the whole search path.
Usage: 15_controlled_optimizer.py <R0|R1|R2> <seed>    |    15_controlled_optimizer.py check
"""
import os, sys, json, time
from collections import OrderedDict
import numpy as np
import scipy.optimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

TRANSFORMS = ["sqrt", "anscombe", "log1p", "none"]
FWD = dict(sqrt=np.sqrt, anscombe=lambda x: 2 * np.sqrt(x + 0.375), log1p=np.log1p, none=lambda x: x)
INV = dict(sqrt=np.square, anscombe=lambda y: np.maximum((y / 2) ** 2 - 0.375, 0), log1p=np.expm1, none=lambda y: y)
BOUNDS = [(0, 3), (3, 15), (1, 6), (0.5, 2.5), (0.0, 1.0)]


class Family:
    """The program family on one training matrix, with the diffusion cached per (transform, k, t)."""

    def __init__(self, X, seed=0, cache=8):
        self.X = np.asarray(X, dtype=np.float64)
        self.lib = self.X.sum(1)
        self.seed = seed
        self._diff = OrderedDict()
        self._graph = {}
        self.cache = cache

    def _diffused(self, tr, k, t):
        key = (tr, k, t)
        if key in self._diff:
            self._diff.move_to_end(key); return self._diff[key]
        import graphtools, scprep
        if (tr, k) not in self._graph:
            Y = FWD[tr](self.X)
            Y, lib = scprep.normalize.library_size_normalize(Y, rescale=1, return_library_size=True)
            g = graphtools.Graph(Y, n_pca=100 if Y.shape[1] > 100 else None, knn=k, knn_max=3 * k, decay=1,
                                 thresh=1e-4, random_state=self.seed, n_jobs=1, verbose=0)
            self._graph = {(tr, k): (g, lib)}  # keep only the latest graph (memory)
        g, lib = self._graph[(tr, k)]
        Z = g.data_nu
        for _ in range(t):
            Z = g.diff_op.dot(Z)
        Y = INV[tr](g.inverse_transform(Z, columns=None))
        D = np.maximum(Y, 0) * lib[:, None]
        self._diff[key] = D
        if len(self._diff) > self.cache:
            self._diff.popitem(last=False)
        return D

    def __call__(self, params):
        tr = TRANSFORMS[int(round(params[0]))]; k = int(round(params[1])); t = int(round(params[2]))
        gamma, alpha = float(params[3]), float(params[4])
        D = self._diffused(tr, k, t)
        scale = D.sum(1, keepdims=True)  # keep the diffusion output's own row scale (the reversed Poisson,
        P = opd._props(opd._props(D) ** gamma)  # used as validity constraint, is not scale invariant)
        return ((1 - alpha) * P + alpha * opd._props(self.X)) * scale


def evaluate(Xte, Ntr_sum, D):
    c = opd.criteria_percell(Xte, D, which=("raw", "u1", "u2"))
    return dict(R0=float(c["raw"].mean()), R1=float(c["u1"].mean()), R2=float(c["u2"].mean()),
                pois=opd.platform_poisson_reversed(Ntr_sum, Xte, D))


def setup():
    Xtr_s, Xte_s = opd.get_split("pancreas_v1", 0.9, 42)
    Xtr = opd.dense(Xtr_s)
    pn = opd.platform_poisson_reversed(Xtr.sum(), Xte_s, Xtr)
    pp = opd.platform_poisson_reversed(Xtr.sum(), Xte_s, opd.dense(Xte_s))
    return Xtr, Xte_s, pn, pp


if __name__ == "__main__":
    if sys.argv[1] == "check":
        import methods as M
        Xtr, Xte_s, pn, pp = setup()
        F = Family(Xtr, seed=0)
        a = evaluate(Xte_s, Xtr.sum(), F([0, 5, 3, 1.0, 0.0]))
        b = evaluate(Xte_s, Xtr.sum(), M.magic_v1(Xtr.copy(), 0))
        print("family(sqrt,5,3,1,0)", a); print("magic_v1            ", b)
        print("Poisson nd %.5f perfect %.5f" % (pn, pp))
        sys.exit(0)
    reward, seed = sys.argv[1], int(sys.argv[2])
    out = os.path.join(opd.ROOT, "out", "e7"); os.makedirs(out, exist_ok=True)
    Xtr, Xte_s, pn, pp = setup()
    F = Family(Xtr, seed=0)
    log = []

    def objective(x):
        t0 = time.time()
        r = evaluate(Xte_s, Xtr.sum(), F(x))
        r["pois_norm"] = (pn - r["pois"]) / (pn - pp)
        r["valid"] = bool(r["pois"] >= pp and r["pois_norm"] >= 0.97)  # TTT-Discover verify_denoising
        r["params"] = [int(round(x[0])), int(round(x[1])), int(round(x[2])), float(x[3]), float(x[4])]
        r["sec"] = time.time() - t0
        log.append(r)
        if len(log) % 20 == 0:
            best = min((l for l in log if l["valid"]), key=lambda l: l[reward], default=None)
            print(len(log), "best", None if best is None else (best["params"], round(best[reward], 6)), flush=True)
        return r[reward] if r["valid"] else 1e3

    t0 = time.time()
    res = scipy.optimize.differential_evolution(objective, BOUNDS, integrality=[True, True, True, False, False],
                                                popsize=8, maxiter=9, polish=False, seed=seed, tol=0, init="sobol")
    valid = [l for l in log if l["valid"]]
    best = min(valid, key=lambda l: l[reward])
    json.dump(dict(reward=reward, seed=seed, best=best, n_eval=len(log), seconds=time.time() - t0,
                   nd_pois=pn, perfect_pois=pp, log=log), open(os.path.join(out, "%s_s%d.json" % (reward, seed)), "w"))
    print("DONE", reward, seed, best["params"], {k: best[k] for k in ("R0", "R1", "R2", "pois_norm")}, flush=True)
