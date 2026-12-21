"""Accuracy check of opd.expected_transform against direct binomial sums (exact, no grid)."""
import os, sys
import numpy as np, scipy.stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
rng = np.random.default_rng(1)
worst = 0.0
for n in [1, 2, 5, 60, 300, 2000, 20000, 200000]:
    P = np.concatenate([[0, 1e-7, 1e-5, 0.5, 0.99, 0.9999, 1.0], 10 ** rng.uniform(-6, -1.2, 60)])[None, :]
    for s in [1.0, 1e4 / n]:
        approx = opd.expected_transform(P, [n], [s])[0]
        exact = []
        for p in P[0]:
            mu = n * p; K = int(min(n, mu + 15 * np.sqrt(mu) + 40))
            k = np.arange(K + 1)
            exact.append(scipy.stats.binom.pmf(k, n, p) @ np.log1p(s * k))
        err = np.abs(approx - np.array(exact)).max()
        worst = max(worst, err)
        print("n=%6d s=%8.3f max abs err %.2e" % (n, s, err))
print("WORST", worst)
