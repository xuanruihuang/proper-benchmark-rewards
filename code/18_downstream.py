"""E6(i) (notes/openproblems_denoise_icml_plan.md): cell-type recovery after denoising, on the datasets that carry
cell-type annotations (pancreas_v1: obs 'celltype'; tms_lung_v1: obs 'cell_type').

For one (dataset, seed) at train_frac 0.9: every method is run on the training molecules; its output -> log1p(CP10k)
-> top 50 principal components (sklearn PCA, random_state 0) -> 5-fold stratified cross-validated kNN classifier
(k = 15) accuracy and macro-F1 of the annotated cell type. Cell types with fewer than 10 cells are dropped.
Also reported for the test molecules themselves ('perfect') as a reference.
Writes out/downstream/<dataset>_s<seed>.json. Descriptive, no decision rule.
Usage: 18_downstream.py <dataset> <seed>
"""
import os, sys, json, time, traceback
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd
import methods as M

LABEL = dict(pancreas_v1="celltype", tms_lung_v1="cell_type")
name, seed = sys.argv[1], int(sys.argv[2])
out = os.path.join(opd.ROOT, "out", "downstream"); os.makedirs(out, exist_ok=True)
os.makedirs(os.path.join(opd.ROOT, "tmp"), exist_ok=True)
obs = pd.read_csv(os.path.join(opd.ROOT, "data_v1", name, "obs.csv"), index_col=0)
y = obs[LABEL[name]].astype(str).to_numpy()
Xtr_s, Xte_s = opd.get_split(name, 0.9, seed)
assert Xtr_s.shape[0] == len(y)
vc = pd.Series(y).value_counts()
keep = np.isin(y, vc[vc >= 10].index)
y = y[keep]
Xtr = opd.dense(Xtr_s)


def score(D):
    L = opd.log_cp10k(np.maximum(np.asarray(D, dtype=np.float64), 0))[keep]
    Z = PCA(n_components=50, random_state=0).fit_transform(L)
    pred = cross_val_predict(KNeighborsClassifier(n_neighbors=15), Z, y,
                             cv=StratifiedKFold(5, shuffle=True, random_state=0))
    return dict(accuracy=float(accuracy_score(y, pred)), macro_f1=float(f1_score(y, pred, average="macro")))


res = dict(dataset=name, seed=seed, n_cells=int(keep.sum()), n_types=int((vc >= 10).sum()), methods={})
res["methods"]["perfect"] = score(opd.dense(Xte_s))
res["methods"]["nd"] = score(Xtr)
Dm = M.magic_v1(Xtr.copy(), seed)
res["methods"]["magic"] = score(Dm)
res["methods"]["magic_dm_sink"] = score(opd.depth_map(Dm, Xtr.sum(1) * 0.1 / 0.9, sink=True))
del Dm
for m in ["magic_v11", "knn", "alra", "dca", "cellmapper", "ttt", "ttt_mse", "evoduet", "simpletes", "pr39", "aster", "tusoai"]:
    try:
        t0 = time.time()
        res["methods"][m] = score(M.METHODS[m](Xtr.copy(), seed))
        res["methods"][m]["seconds"] = time.time() - t0
    except Exception:
        res["methods"][m] = dict(failed=traceback.format_exc()[-400:])
    print(m, res["methods"][m], flush=True)
json.dump(res, open(os.path.join(out, "%s_s%d.json" % (name, seed)), "w"), indent=1)
print("DONE", name, seed, flush=True)
