"""E8: numerical check of Propositions 1-2 of the ICML paper (exact binomial / Poisson sums, no sampling).

Proposition 1 (platform metric). Test count X ~ Binomial(N, p) (or Poisson(mu), mu = N p), s = 1e4 / N,
f(x) = log(1 + s x). The per-entry minimiser of E[(f(X) - v)^2] is v* = E f(X), and with v_true = f(E X) = log(1 + 1e4 p):
  (a) v* <= v_true (Jensen), equality iff X is degenerate;
  (b) Poisson: (1 - e^{-mu}) log(1+s) <= v* <= mu log(1+s);  Binomial: P(X>=1) log(1+s) <= v* <= mu log(1+s);
  (c) v*/v_true -> log(1+s)/s as mu -> 0;
  (d) excess platform risk of the true value over the optimum = (v_true - v*)^2.
Proposition 2 (rescaled criteria). g(q) = E_{Y~Bin(N,q)} f(Y) is strictly increasing in q, so the per-entry rescaled
log-MSE E[(f(X) - g(q))^2] is uniquely minimised at q = p; the count-scale Poisson loss
sum_j (N q_j - X_j log(N q_j)) subject to sum_j q_j = 1 is minimised at q = p (Gibbs).
Prints the worst violation of each statement over a grid; all should be <= 1e-12 (or the stated limit error small).
Usage: python 20_theory_check.py
"""
import numpy as np
from scipy.stats import binom, poisson

rng = np.random.default_rng(0)
worst = dict(jensen=-np.inf, lower=-np.inf, upper=-np.inf, excess=0.0, mono=-np.inf, prop2_min=-np.inf)
lim = []
for N in [100, 300, 1000, 3000, 10000, 30000]:
    s = 1e4 / N
    for p in np.geomspace(1e-7, 0.05, 60):
        mu = N * p
        k = np.arange(0, int(N * p + 60 * np.sqrt(N * p + 1) + 60))
        k = k[k <= N]
        for dist in ("binom", "pois"):
            w = binom.pmf(k, N, p) if dist == "binom" else poisson.pmf(k, mu)
            f = np.log1p(s * k)
            vstar = float((w * f).sum())
            vtrue = float(np.log1p(1e4 * p))
            p_pos = float(w[1:].sum())
            worst["jensen"] = max(worst["jensen"], vstar - vtrue)
            worst["lower"] = max(worst["lower"], p_pos * np.log1p(s) - vstar)
            worst["upper"] = max(worst["upper"], vstar - mu * np.log1p(s))
            # excess risk identity: E[(f - vtrue)^2] - E[(f - vstar)^2] = (vtrue - vstar)^2
            lhs = float((w * (f - vtrue) ** 2).sum() - (w * (f - vstar) ** 2).sum())
            worst["excess"] = max(worst["excess"], abs(lhs - (vtrue - vstar) ** 2))
            if dist == "pois" and mu < 1e-4:
                lim.append(abs(vstar / vtrue - np.log1p(s) / s) / (np.log1p(s) / s))
    # Proposition 2: g(q) increasing; rescaled risk minimised at q = p (grid search around p)
    for p in [1e-4, 1e-3, 1e-2]:
        k = np.arange(0, N + 1)
        fk = np.log1p(s * k)
        g = lambda q: float((binom.pmf(k, N, q) * fk).sum())
        qs = np.linspace(p * 0.5, p * 1.5, 201)
        gs = np.array([g(q) for q in qs])
        worst["mono"] = max(worst["mono"], float(-(np.diff(gs)).min()))
        wp = binom.pmf(k, N, p)
        risk = np.array([float((wp * (fk - gq) ** 2).sum()) for gq in gs])
        worst["prop2_min"] = max(worst["prop2_min"], abs(qs[int(np.argmin(risk))] - p) / p - 0.5 / 200 * 2)
# Poisson / multinomial: sum_j (N q_j - x_j log(N q_j)) with sum q = 1, expected over X ~ Mult(N, p) -> minimised at p
gibbs = -np.inf
for _ in range(200):
    G = 50
    p = rng.dirichlet(np.ones(G) * 0.3)
    N = 2000
    def risk(q):
        return float((N * q - N * p * np.log(N * q)).sum())
    r0 = risk(p)
    for _ in range(20):
        q = rng.dirichlet(np.ones(G) * 0.3) * 0.2 + 0.8 * p
        gibbs = max(gibbs, r0 - risk(q))
print("Prop 1(a) Jensen  max(v* - v_true)                  %.3e  (<= 0)" % worst["jensen"])
print("Prop 1(b) lower   max(P(X>=1)log(1+s) - v*)         %.3e  (<= 0)" % worst["lower"])
print("Prop 1(b) upper   max(v* - mu log(1+s))             %.3e  (<= 0)" % worst["upper"])
print("Prop 1(c) limit   max rel. error at mu < 1e-4        %.3e" % max(lim))
print("Prop 1(d) excess  max |identity error|               %.3e" % worst["excess"])
print("Prop 2    g increasing: max decrease                 %.3e  (<= 0)" % worst["mono"])
print("Prop 2    argmin rescaled risk off p beyond grid     %.3e  (<= 0)" % worst["prop2_min"])
print("Prop 2    Poisson/Gibbs: max(risk(p) - risk(q))      %.3e  (<= 0)" % gibbs)
