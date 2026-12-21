"""E7b worker: score one candidate program (a file defining magic_denoise) on the pancreas_v1 split with seed 42.

Runs the candidate with TTT-Discover's preamble of imports and its validity checks (finite, non-negative, max not
above the training total), then prints one line 'RESULT {json}' with R0 (platform metric), R1 (U1), R2 (U2),
the reversed Poisson and its normalised value, and valid (TTT-Discover verify_denoising: reversed Poisson not below
the perfect control's, normalised >= 0.97).
Usage: 17b_eval_candidate.py <candidate.py>
"""
import os, sys, json, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

PREAMBLE = """import numpy as np
import scipy
import scipy.sparse
from scipy import linalg
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.sparse import csr_matrix, issparse
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.cluster import KMeans
import graphtools
import scprep
import anndata
import scanpy as sc
import sklearn.metrics
import math
import random
"""


def main():
    try:
        code = open(sys.argv[1]).read()
        ns = {}
        exec(compile(PREAMBLE + "\n" + code, "candidate", "exec"), ns)
        Xtr_s, Xte_s = opd.get_split("pancreas_v1", 0.9, 42)
        Xtr = opd.dense(Xtr_s)
        D = np.asarray(ns["magic_denoise"](Xtr.copy(), random_state=42), dtype=np.float64)
        if D.shape != Xtr.shape:
            raise ValueError("shape %s" % (D.shape,))
        if not np.isfinite(D).all() or (D < 0).any() or D.max() > Xtr.sum():
            print("RESULT " + json.dumps(dict(ok=False, msg="invalid output (TTT-Discover checks)"))); return
        c = opd.criteria_percell(Xte_s, D, which=("raw", "u1", "u2"))
        pois = opd.platform_poisson_reversed(Xtr.sum(), Xte_s, D)
        pn = opd.platform_poisson_reversed(Xtr.sum(), Xte_s, Xtr)
        pp = opd.platform_poisson_reversed(Xtr.sum(), Xte_s, opd.dense(Xte_s))
        pnorm = (pn - pois) / (pn - pp)
        print("RESULT " + json.dumps(dict(ok=True, R0=float(c["raw"].mean()), R1=float(c["u1"].mean()),
                                          R2=float(c["u2"].mean()), pois=float(pois), pois_norm=float(pnorm),
                                          valid=bool(pois >= pp and pnorm >= 0.97))))
    except Exception as e:
        print("RESULT " + json.dumps(dict(ok=False, msg=traceback.format_exc()[-400:])))


main()
