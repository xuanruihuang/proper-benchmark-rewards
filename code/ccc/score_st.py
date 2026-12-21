"""L3 (prereg_limits): score the OP v1 source-target subtask (mouse brain atlas) with the v1 metric code
(ccc_metric.py, merge_keys = [source, target] as in v1 source_target/api.py).
Predictors: constant score, full random rankings (10,000 draws), the v1 random_events baseline (seed 1),
true_events (sanity), and the LIANA methods (logfc, sca, natmi, connectome; max and sum)."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/data/hxr/openproblems_denoise/code/ccc")
from ccc_metric import join_truth_and_pred, auprc_gt, odds_ratio_gt, aggregate_method_scores

ROOT = "/dev/shm/hxr_opd/ccc"
D = "/data/hxr/openproblems_denoise/data/ccc_st"
OUT = "/data/hxr/openproblems_denoise/out/ccc_st"
os.makedirs(OUT, exist_ok=True)
MK = ["source", "target"]
tgt = pd.read_csv(D + "/ccc_target_st.csv")
cats = pd.read_csv(D + "/labels_st.csv")["label"].astype(str).tolist()
N = tgt.shape[0]; P = int(tgt.response.sum()); base = P / N
print(f"truth rows {N}, positives {P}, base rate {base:.6f}, top_n {int(N * 0.05)}, (1+base)/2 = {(1 + base) / 2:.6f}")


def score(pred):
    gt = join_truth_and_pred(tgt, pred[MK + ["score"]], merge_keys=MK)
    gt["score"] = gt["score"].astype(float)
    a = auprc_gt(gt)
    o, h = odds_ratio_gt(gt, N, return_hits=True)
    n_scored = int(tgt.merge(pred, on=MK, how="inner").shape[0])
    return a, o, h, n_scored


rows = []
def add(name, pred):
    a, o, h, n = score(pred)
    rows.append(dict(predictor=name, auprc=a, odds_ratio=o, top_hits=h, n_truth_rows_scored=n))
    print(f"{name:22s} AUPRC {a:.6f}  OR {o:.6f}  hits {h}  scored {n}", flush=True)

# constant over all source x target label pairs
const = pd.DataFrame([(s, t, 1.0) for s in cats for t in cats], columns=["source", "target", "score"])
add("constant", const)
# true events (v1 baseline): response used as score
add("true_events", tgt.rename({"response": "score"}, axis=1))
# v1 random_events baseline, verbatim (seed 1, 1000 events; ligand/receptor columns irrelevant here)
if os.path.exists(D + "/consensus_liana019_mouse.csv"):
    res = pd.read_csv(D + "/consensus_liana019_mouse.csv")
    rng = np.random.default_rng(seed=1)
    re = pd.DataFrame({
        "ligand": rng.choice(res["ligand_genesymbol"], 1000),
        "receptor": np.random.choice(res["receptor_genesymbol"], 1000),
        "source": rng.choice(cats, 1000),
        "target": rng.choice(cats, 1000),
        "score": rng.uniform(0, 1, 1000)})
    re = re.loc[~re[MK].duplicated()]
    add("random_events_v1", re)
else:
    print("no mouse resource yet; random_events_v1 skipped")

# LIANA methods
cols = {"logfc": "logfc_comb", "sca": "LRscore", "natmi": "edge_specificity", "connectome": "weight_sc", "cellphonedb": "lr.mean"}
for m, c in cols.items():
    f = f"{OUT}/liana_st_{m}.csv"
    if not os.path.exists(f):
        print("missing", f); continue
    d = pd.read_csv(f)
    d["score"] = np.where(d["pvalue"] <= 0.05, d["lr.mean"], 0) if m == "cellphonedb" else d[c]
    for how in ("max", "sum"):
        add(f"{m}_{how}", aggregate_method_scores(d, how, merge_keys=MK))

# full random rankings of all truth rows
rr = np.random.default_rng(20261215)
na = []
for _ in range(10000):
    g = tgt.copy(); g["score"] = rr.random(N)
    na.append(auprc_gt(g))
na = np.array(na)
null = dict(n_draws=10000, auprc_mean=float(na.mean()), auprc_sd=float(na.std()), auprc_q01=float(np.percentile(na, 1)),
            auprc_q99=float(np.percentile(na, 99)), auprc_max=float(na.max()))
tab = pd.DataFrame(rows)
const_a = float(tab.loc[tab.predictor == "constant", "auprc"].iloc[0])
liana = tab[tab.predictor.str.contains("_max|_sum")]
summary = dict(truth_rows=N, positives=P, base_rate=base, constant_auprc=const_a, predicted_constant=(1 + base) / 2,
               constant_equals_prediction=bool(abs(const_a - (1 + base) / 2) < 1e-9),
               best_liana=liana.sort_values("auprc").iloc[-1][["predictor", "auprc"]].to_dict() if len(liana) else None,
               constant_beats_all_liana=bool(len(liana) and (const_a > liana.auprc).all()), random_null=null)
pd.set_option("display.width", 200)
print(tab.round(6).to_string(index=False))
print(json.dumps(summary, indent=1, default=str))
tab.to_csv(OUT + "/st_scores.csv", index=False)
json.dump(summary, open(OUT + "/st_summary.json", "w"), indent=1, default=str)
