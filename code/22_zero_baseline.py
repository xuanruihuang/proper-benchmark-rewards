"""Post hoc (12-05, after the E7b smoke test produced it): the all-zero output as a reference.

An output with every entry zero has log1p(CP10k) = 0 everywhere (scanpy's normalize_total leaves zero rows at zero),
so its platform metric is the mean squared log-normalised test entry; the platform's reversed Poisson of a zero output
is the mean test count; U1 is undefined in the limit (log 0), reported with the 1e-6 floor; U2 equals the platform
metric (the expectation of log1p(sY) with Y ~ Binomial(N, 0) is 0).
For every dataset (platform 17 and the three v1.0.0 datasets) and seed at train_frac 0.9 (pancreas_v1 also seed 42):
platform metric of zero, nd, MAGIC v1.0.0; normalised reversed Poisson of zero; whether zero beats MAGIC v1.0.0 on the
platform metric and whether it passes TTT-Discover's validity check (0.97 <= normalised reversed Poisson <= 1).
Writes out/analysis/zero_baseline.json.  Usage: 22_zero_baseline.py
"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

out = {}
names = opd.DATASETS + ["pancreas_v1", "pbmc_v1", "tms_lung_v1"]
for d in names:
    S = [0, 1, 2, 3, 4] + ([42] if d == "pancreas_v1" else [])
    for s in S:
        Xtr, Xte = opd.get_split(d, 0.9, s)
        n = Xte.shape[0]
        acc = 0.0
        for i0 in range(0, n, opd.BLOCK):
            L = opd.log_cp10k(opd.dense(Xte[i0:i0 + opd.BLOCK]))
            acc += float((L ** 2).sum())
        zero_raw = acc / (Xte.shape[0] * Xte.shape[1])
        pz = float(Xte.sum()) / (Xte.shape[0] * Xte.shape[1])           # reversed Poisson of the zero output
        pn = opd.platform_poisson_reversed(float(Xtr.sum()), Xte, opd.dense(Xtr))
        pp = opd.platform_poisson_reversed(float(Xtr.sum()), Xte, opd.dense(Xte))
        pnorm = (pn - pz) / (pn - pp)
        rec = dict(zero_raw=zero_raw, zero_pois=pz, zero_pois_norm=pnorm, ttt_valid=bool(pz >= pp and pnorm >= 0.97))
        f = os.path.join(opd.ROOT, "out", "runs", d, "f0.9_s%d" % s)
        for m in ("nd", "magic", "magic_v11", "ttt"):
            if os.path.exists(os.path.join(f, m + ".npz")):
                rec[m + "_raw"] = float(np.load(os.path.join(f, m + ".npz"))["full__raw"].mean())
        if "magic_raw" in rec:
            rec["zero_beats_magic"] = bool(zero_raw < rec["magic_raw"])
        out.setdefault(d, {})[s] = rec
        print(d, s, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
json.dump(out, open(os.path.join(opd.ROOT, "out", "analysis", "zero_baseline.json"), "w"), indent=1)
