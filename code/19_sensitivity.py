"""E9 (notes/openproblems_denoise_icml_plan.md): does the TTT vs MAGIC v1.0.0 conclusion depend on choices of the
criterion? Seed 0, train_frac 0.9, one dataset; nd, MAGIC v1.0.0, MAGIC v1.1 and TTT are rerun (denoised matrices
were not stored by the main run) and scored under:
  target    normalisation target t in {1e4 (platform), 1e6, median test depth}: platform-style metric
            MSE(log1p(t p_test), log1p(t p_hat)) and the rescaled version MSE(log1p(t X''/N''), E[log1p(t Y/N'')]),
            Y ~ Binomial(N'', p_hat)
  hvg       only the 2,000 genes with the largest variance of log1p(CP10k) of the training counts (proportions still
            over all genes)
  deep      only cells with training depth above the dataset median
For each setting: the three methods' platform-style and rescaled values; the sign of TTT - MAGIC under each.
Writes out/sensitivity/<dataset>.json.  Usage: 19_sensitivity.py <dataset>
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
import methods as M

name = sys.argv[1]
out = os.path.join(opd.ROOT, "out", "sensitivity"); os.makedirs(out, exist_ok=True)
os.makedirs(os.path.join(opd.ROOT, "tmp"), exist_ok=True)
Xtr_s, Xte_s = opd.get_split(name, 0.9, 0)
Xtr = opd.dense(Xtr_s)
Ntr = Xtr.sum(1)
Nte = np.asarray(Xte_s.sum(1), dtype=np.float64).ravel()
n, g = Xtr.shape
Ltr = opd.log_cp10k(Xtr)
hvg = np.argsort(-Ltr.var(0))[:2000]
del Ltr
deep = Ntr > np.median(Ntr)
targets = {"1e4": 1e4, "1e6": 1e6, "median_test_depth": float(np.median(Nte))}
outs = dict(nd=Xtr, magic=M.magic_v1(Xtr.copy(), 0), magic_v11=M.magic_v11(Xtr.copy(), 0),
            ttt=np.maximum(M.ttt(Xtr.copy(), 0), 0))


def scores(D):
    acc = {}
    for i0 in range(0, n, opd.BLOCK):
        i1 = min(n, i0 + opd.BLOCK)
        X = opd.dense(Xte_s[i0:i1]); N = X.sum(1); P = opd._props(D[i0:i1]); Pt = opd._props(X)
        sets = {"all": (slice(None), slice(None)), "hvg": (slice(None), hvg), "deep": (deep[i0:i1], slice(None))}
        for tl, t in targets.items():
            plat = (np.log1p(t * Pt) - np.log1p(t * P)) ** 2
            sc = np.divide(t, N, out=np.zeros_like(N), where=N > 0)
            resc = (np.log1p(sc[:, None] * X) - opd.expected_transform(P, N, sc)) ** 2
            for sl, (ri, ci) in sets.items():
                if sl != "all" and tl != "1e4":
                    continue  # gene / cell subsets only at the platform's target
                for kind, E in (("platform", plat), ("rescaled", resc)):
                    k = "%s|%s|%s" % (kind, tl, sl)
                    e = E[ri][:, ci]
                    a = acc.setdefault(k, [0.0, 0])
                    a[0] += float(e.sum()); a[1] += e.size
    return {k: v[0] / v[1] for k, v in acc.items()}


res = {m: scores(np.asarray(D, dtype=np.float64)) for m, D in outs.items()}
signs = {k: dict(ttt_minus_magic=res["ttt"][k] - res["magic"][k],
                 ttt_better=bool(res["ttt"][k] < res["magic"][k])) for k in res["ttt"]}
json.dump(dict(dataset=name, targets=targets, scores=res, ttt_vs_magic=signs),
          open(os.path.join(out, name + ".json"), "w"), indent=1)
for k in sorted(signs):
    print("%-38s ttt-magic %+.5f %s" % (k, signs[k]["ttt_minus_magic"], "TTT better" if signs[k]["ttt_better"] else "MAGIC better"))
