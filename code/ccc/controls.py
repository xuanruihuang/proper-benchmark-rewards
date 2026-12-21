"""C0-C5 controls + diagnostics for OP v1 ligand-target, with ligand-cluster bootstrap and random null.
Legal controls use only expression, labels and the LR resource (never ccc_target['response'])."""
import os, sys, json
import numpy as np, pandas as pd, anndata, scipy.sparse
sys.path.insert(0, "/data/hxr/openproblems_denoise/code/ccc")
from ccc_metric import join_truth_and_pred, auprc_gt, odds_ratio_gt, aggregate_method_scores

ROOT = "/dev/shm/hxr_opd/ccc"
OUT = ROOT + "/out"
rng = np.random.default_rng(20261130)
tgt = pd.read_csv(ROOT + "/data/ccc_target.csv")
N = tgt.shape[0]
res = pd.read_csv(ROOT + "/data/consensus_liana019.csv")[["ligand_genesymbol", "receptor_genesymbol"]].drop_duplicates()
a = anndata.read_h5ad(ROOT + "/data/prep.h5ad")
lab = a.obs["label"].astype(str).values
types = list(a.obs["label"].cat.categories)
genes = pd.Index(a.var.index)
X = scipy.sparse.csr_matrix(a.layers["logcounts"])

def type_means(labels):
    M = np.zeros((len(types), X.shape[1]))
    for i, t in enumerate(types):
        idx = np.where(labels == t)[0]
        M[i] = np.asarray(X[idx].mean(axis=0)).ravel()
    return pd.DataFrame(M, index=types, columns=genes)

def cplx_mean(M, ent):  # complex -> min over subunits (NaN if a subunit is absent)
    subs = ent.split("_")
    if not all(s in M.columns for s in subs):
        return pd.Series(np.nan, index=M.index)
    return M[subs].min(axis=1)

ligands = sorted(res["ligand_genesymbol"].unique())
def grid(fn):  # all resource ligands x all types
    rows = [(l, t, fn(l, t)) for l in ligands for t in types]
    return pd.DataFrame(rows, columns=["ligand", "target", "score"]).dropna()

def c3_pred(M):
    recs = res.groupby("ligand_genesymbol")["receptor_genesymbol"].apply(list).to_dict()
    cache = {r: cplx_mean(M, r) for r in res["receptor_genesymbol"].unique()}
    rows = []
    for l in ligands:
        mat = pd.concat([cache[r] for r in recs[l]], axis=1)
        v = mat.max(axis=1, skipna=True)
        rows += [(l, t, v[t]) for t in types]
    return pd.DataFrame(rows, columns=["ligand", "target", "score"]).dropna()

M = type_means(lab)
preds = {}
# C0 constant
preds["C0_constant"] = grid(lambda l, t: 1.0)
# C1 target marginal
ncell = pd.Series(lab).value_counts()
preds["C1a_target_ncells"] = grid(lambda l, t: float(ncell[t]))
rec_genes = sorted({s for r in res["receptor_genesymbol"] for s in r.split("_") if s in genes})
rsum = M[rec_genes].sum(axis=1)
preds["C1b_target_receptor_total"] = grid(lambda l, t: float(rsum[t]))
# C2 ligand marginal
nrec = res.groupby("ligand_genesymbol")["receptor_genesymbol"].nunique()
preds["C2a_ligand_n_receptors"] = grid(lambda l, t: float(nrec[l]))
gmean = pd.Series(np.asarray(X.mean(axis=0)).ravel(), index=genes)
def lig_global(l):
    subs = l.split("_")
    return float(min(gmean[s] for s in subs)) if all(s in genes for s in subs) else np.nan
lg = {l: lig_global(l) for l in ligands}
preds["C2b_ligand_global_expr"] = grid(lambda l, t: lg[l])
# C3 receiver-side expression only
preds["C3_target_receptor_expr_max"] = c3_pred(M)
# C5 shuffled labels: C3
for s_ in range(1, 11):
    preds[f"C5_shuffled_C3_s{s_}"] = c3_pred(type_means(np.random.default_rng(s_).permutation(lab)))

# LIANA methods (R liana 0.1.9 outputs), aggregated as OP does
liana_cols = {"logfc": "logfc_comb", "sca": "LRscore", "natmi": "edge_specificity", "connectome": "weight_sc", "cellphonedb": "lr.mean"}
liana_loaded = {}
for m, col in liana_cols.items():
    for sh in range(0, 11):
        f = f"{OUT}/liana_{m}_shuf{sh}.csv"
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        if m == "cellphonedb":
            d["score"] = np.where(d["pvalue"] <= 0.05, d["lr.mean"], 0)
        else:
            d["score"] = d[col]
        for how in ("max", "sum"):
            name = f"{m}_{how}" + (f"_SHUFFLED_s{sh}" if sh else "")
            preds[name] = aggregate_method_scores(d, how)
            liana_loaded[name] = True
# C0b: logfc_max top-k kept, rest unscored (ties at bottom)
if "logfc_max" in preds:
    lf = preds["logfc_max"]
    # restrict ranking to pairs that exist in truth? No: a method cannot know truth rows; take global top-k over all predictions
    for k in (10, 40, 100):
        preds[f"C0b_logfc_max_top{k}_rest_tied"] = lf.sort_values("score", ascending=False, kind="mergesort").head(k)
    # also top-k among the 28 truth ligands' pairs (k counted within truth rows) -- shows the interpolation exploit
    lf_t = tgt[["ligand", "target"]].merge(lf, on=["ligand", "target"], how="left").dropna()
    for k in (10, 40, 100):
        preds[f"C0b_logfc_max_truthrows_top{k}_rest_tied"] = lf_t.sort_values("score", ascending=False, kind="mergesort").head(k)

# extra predictions written by other scripts (C4 SNR etc.)
import glob
for f in sorted(glob.glob(OUT + "/extra_pred_*.csv")):
    preds[os.path.basename(f)[len("extra_pred_"):-4]] = pd.read_csv(f)

# Diagnostics (USE LABELS; not legal methods)
R = tgt.pivot(index="ligand", columns="target", values="response")
lolo = {(l, t): R.drop(index=l)[t].mean() for l in R.index for t in R.columns}
loto = {(l, t): R.drop(columns=t).loc[l].mean() for l in R.index for t in R.columns}
preds["D1_LOLO_target_rate"] = pd.DataFrame([(l, t, v) for (l, t), v in lolo.items()], columns=["ligand", "target", "score"])
preds["D2_LOTO_ligand_rate"] = pd.DataFrame([(l, t, v) for (l, t), v in loto.items()], columns=["ligand", "target", "score"])
preds["D3_LOLO+LOTO"] = pd.DataFrame([(l, t, lolo[(l, t)] + loto[(l, t)]) for (l, t) in lolo], columns=["ligand", "target", "score"])

# ---------- scoring ----------
def hits_tie_avg(gt, reps=200):
    s = gt["score"].values; y = gt["response"].values.astype(int); n = int(N * 0.05)
    h = []
    for _ in range(reps):
        p = rng.permutation(len(s))
        o = p[np.argsort(-s[p], kind="mergesort")][:n]
        h.append(y[o].sum())
    return float(np.mean(h))

lig_list = sorted(tgt["ligand"].unique())
B = 1000
boot_idx = [rng.choice(len(lig_list), len(lig_list), replace=True) for _ in range(B)]
gts = {}
rows = []
for name, p in preds.items():
    n_scored = int(tgt.merge(p, on=["ligand", "target"], how="inner").shape[0])
    if n_scored == 0:
        print(name, "no truth rows scored; skipped"); continue
    gt = join_truth_and_pred(tgt, p[["ligand", "target", "score"]])
    gt["score"] = gt["score"].astype(float)
    gts[name] = gt
    au = auprc_gt(gt); orr, hits = odds_ratio_gt(gt, N, return_hits=True)
    groups = {l: gt[gt["ligand"] == l] for l in lig_list}
    ba, bh = [], []
    for bi in boot_idx:
        g = pd.concat([groups[lig_list[i]] for i in bi], ignore_index=True)
        if g["response"].sum() == 0:
            continue
        ba.append(auprc_gt(g)); bh.append(odds_ratio_gt(g, N, return_hits=True)[1])
    from sklearn.metrics import average_precision_score
    rows.append(dict(predictor=name, n_truth_rows_scored=n_scored, avg_precision=average_precision_score(gt["response"].astype(int), gt["score"]), auprc=au, auprc_lo=np.percentile(ba, 2.5), auprc_hi=np.percentile(ba, 97.5),
                     or_transformed=orr, top40_hits=hits, hits_tie_avg=hits_tie_avg(gt), hits_lo=np.percentile(bh, 2.5), hits_hi=np.percentile(bh, 97.5)))
    print(name, f"{au:.4f}", hits, flush=True)
tab = pd.DataFrame(rows)

# paired differences vs logfc_max
if "logfc_max" in gts:
    ref = gts["logfc_max"]; refg = {l: ref[ref["ligand"] == l] for l in lig_list}
    da_lo, da_hi, dh_lo, dh_hi = [], [], [], []
    for name in tab["predictor"]:
        gt = gts[name]; groups = {l: gt[gt["ligand"] == l] for l in lig_list}
        da, dh = [], []
        for bi in boot_idx:
            g = pd.concat([groups[lig_list[i]] for i in bi], ignore_index=True)
            r = pd.concat([refg[lig_list[i]] for i in bi], ignore_index=True)
            if g["response"].sum() == 0:
                continue
            da.append(auprc_gt(g) - auprc_gt(r)); dh.append(odds_ratio_gt(g, N, return_hits=True)[1] - odds_ratio_gt(r, N, return_hits=True)[1])
        da_lo.append(np.percentile(da, 2.5)); da_hi.append(np.percentile(da, 97.5)); dh_lo.append(np.percentile(dh, 2.5)); dh_hi.append(np.percentile(dh, 97.5))
    tab["dAUPRC_vs_logfcmax_lo"] = da_lo; tab["dAUPRC_vs_logfcmax_hi"] = da_hi
    tab["dhits_vs_logfcmax_lo"] = dh_lo; tab["dhits_vs_logfcmax_hi"] = dh_hi

# random-ranking null (full random ranking of all 812 rows)
y = tgt["response"].values
na, nh = [], []
for _ in range(10000):
    gt = tgt[["ligand", "target", "response"]].copy(); gt["score"] = rng.random(N)
    na.append(auprc_gt(gt)); nh.append(odds_ratio_gt(gt, N, return_hits=True)[1])
null = dict(auprc_mean=float(np.mean(na)), auprc_sd=float(np.std(na)), auprc_q025=float(np.percentile(na, 2.5)), auprc_q975=float(np.percentile(na, 97.5)),
            auprc_q99=float(np.percentile(na, 99)), p_ge_0248=float(np.mean(np.array(na) >= 0.248)), p_ge_0244=float(np.mean(np.array(na) >= 0.24378)),
            hits_mean=float(np.mean(nh)), hits_sd=float(np.std(nh)), hits_q975=float(np.percentile(nh, 97.5)), hits_q99=float(np.percentile(nh, 99)),
            p_hits_ge15=float(np.mean(np.array(nh) >= 15)), p_hits_ge16=float(np.mean(np.array(nh) >= 16)))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(tab.round(4).to_string(index=False))
print(json.dumps(null, indent=1))
tab.to_csv(OUT + "/controls_table.csv", index=False)
json.dump(null, open(OUT + "/random_null.json", "w"), indent=1)
