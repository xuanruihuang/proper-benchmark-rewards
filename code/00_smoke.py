"""Smoke test of every method on synthetic counts (no real data, no criteria printed)."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import methods as M
os.makedirs(os.path.join(M.ROOT, "tmp"), exist_ok=True)
rng = np.random.default_rng(0)
n, g = int(os.environ.get("SMOKE_N", 400)), int(os.environ.get("SMOKE_G", 3000))
types = rng.integers(0, 5, n)
base = rng.gamma(0.3, 1.0, (5, g)); base /= base.sum(1, keepdims=True)
P = base[types] * rng.gamma(5, 0.2, (n, g)); P /= P.sum(1, keepdims=True)
X = rng.poisson(P * rng.lognormal(np.log(1500), 0.5, n)[:, None]).astype(float)
X = X[:, X.sum(0) > 0]
for m in (sys.argv[1].split(",") if len(sys.argv) > 1 else M.METHODS):
    t0 = time.time()
    try:
        D = M.METHODS[m](X.copy(), 0)
        print("%-10s ok shape=%s finite=%s min=%.3g zero_rows=%d %.1fs" % (
            m, D.shape, np.isfinite(D).all(), D.min(), (D.sum(1) <= 0).sum(), time.time() - t0), flush=True)
    except Exception as e:
        print("%-10s FAILED %r" % (m, e), flush=True)
