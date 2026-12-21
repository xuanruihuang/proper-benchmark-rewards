"""Checks of the split helpers: train + test == counts exactly, inputs untouched, thinning is a sub-count."""
import os, sys
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
rng = np.random.default_rng(0)
C = sp.csr_matrix(rng.poisson(0.3, (300, 500)))
C0 = C.copy()
Xtr, Xte, keep = opd.resplit(C, 0.5, 1)
assert (abs((Xtr + Xte) - C0[:, keep]).sum() == 0)
assert (abs(C - C0).sum() == 0)
T = opd.thin(Xte, 0.2, 3); Xte0 = Xte.copy()
assert (abs(Xte - Xte0).sum() == 0) and (T <= Xte).toarray().all()
print("split checks OK; thinning mean frac %.3f" % (T.sum() / Xte.sum()))
