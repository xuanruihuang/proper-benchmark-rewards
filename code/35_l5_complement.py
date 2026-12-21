"""L5 (notes/openproblems_denoise_prereg_limits.md): E5 with the complement truth (out/truth_complement, written by
OPD_TRUTH=complement 14_downsample_truth.py), analysed exactly as E5 in 21_icml_analysis.py and 34_rerank_truth.py.

For a results directory (default out/truth_complement; out/truth reproduces the paper's E5 as a check):
  per pair (dataset x depth, 3 seeds): each method vs MAGIC v1.0.0 on truth_mse / truth_kl / raw / u1 / u2 with the
      paper's rule (significant if |mean seed difference| > 2 max(seed SE, first-seed cell-bootstrap SE, 1,000 resamples));
  Kendall tau over methods (all outputs except truth, truth_dm), per pair x seed, of raw / u1 / u2 with truth_mse and
      truth_kl; medians;
  median ranks over the 21 pairs (truth, truth_dm, magic_dm_sink excluded), as 34_rerank_truth.py (no .tex written);
  prediction L5: TTT, EvoDuet, Aster, TusoAI significantly worse than MAGIC v1.0.0 on truth_mse in all 21 pairs;
      |median tau(raw, truth_mse)| < 0.3; median tau(u1), tau(u2) > 0.5.
In out/truth_complement each output also carries truth_mse_deep / truth_kl_deep (same run, deep truth), analysed too.
Writes out/analysis/l5_<label>.json.
Usage: 35_l5_complement.py [results_dir] [label]
"""
import os, sys, json, glob
import numpy as np
import scipy.stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

R = opd.ROOT
base = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "out", "truth_complement")
label = sys.argv[2] if len(sys.argv) > 2 else "complement"
rng = np.random.default_rng(0)
READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
FOUR = ["ttt", "evoduet", "aster", "tusoai"]
OTHERS = ["simpletes", "magic_v11", "dca", "cellmapper", "pr39", "ttt_mse", "knn", "alra", "nd", "magic_dm_sink",
          "truth", "truth_dm"]


def resolved(per_seed_a, per_seed_b, cells_a, cells_b, nboot=1000):
    d = np.array(per_seed_a) - np.array(per_seed_b)
    se_s = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
    dd = cells_a - cells_b
    se_c = dd[rng.integers(0, len(dd), (nboot, len(dd)))].mean(1).std(ddof=1)
    return float(d.mean()), float(2 * np.nanmax([se_s, se_c])), float(se_s), float(se_c)


rows = {}
for dpath in glob.glob(os.path.join(base, "*_T*_s*")):
    mf = os.path.join(dpath, "meta.json")
    meta = json.load(open(mf)) if os.path.exists(mf) else None
    if not meta or meta.get("skipped"):
        continue
    if meta["dataset"] in READS and not meta["full_length"]:
        continue
    L = {}
    for f in glob.glob(os.path.join(dpath, "*.npz")):
        z = np.load(f)
        L[os.path.basename(f)[:-4]] = {k: z[k] for k in z.files if k != "seconds"}
    rows[(meta["dataset"], meta["T"], meta["seed"])] = (meta, L)

TKEYS = ["truth_mse", "truth_kl"]
if rows and all("truth_mse_deep" in v for _, L in rows.values() for v in L.values()):
    TKEYS += ["truth_mse_deep", "truth_kl_deep"]
out = {"base": base, "per": {}, "tau": {}, "pred": {}, "counts": {}, "noise": {}}
keys = sorted({(d, T) for d, T, s in rows})
for d, T in keys:
    S = sorted(s for dd, TT, s in rows if dd == d and TT == T)
    Ls = {s: rows[(d, T, s)][1] for s in S}
    ms = sorted(set.intersection(*[set(Ls[s]) for s in S]))
    if "magic" not in ms:
        continue
    per = {}
    for m in ms:
        for c in TKEYS + ["raw", "u1", "u2"]:
            mu, fl, ses, sec = resolved([Ls[s]["magic"][c].mean() for s in S], [Ls[s][m][c].mean() for s in S],
                                        Ls[S[0]]["magic"][c], Ls[S[0]][m][c])
            per.setdefault(m, {})[c] = dict(value=float(np.mean([Ls[s][m][c].mean() for s in S])), diff=mu, floor=fl,
                                            se_seed=ses, se_cell=sec, better=bool(mu > fl), worse=bool(mu < -fl))
    out["per"]["%s|%d" % (d, T)] = dict(n_seeds=len(S), methods=per, meta=rows[(d, T, S[0])][0])
    mv = np.array([Ls[s]["magic"]["truth_mse"].mean() for s in S])
    out["noise"].setdefault("magic_cv", []).append(float(mv.std(ddof=1) / mv.mean()))
    cand = [m for m in ms if m not in ("truth", "truth_dm")]
    for s in S:
        for tcrit in TKEYS:
            tv = [Ls[s][m][tcrit].mean() for m in cand]
            for c in ("raw", "u1", "u2"):
                tau = scipy.stats.kendalltau([Ls[s][m][c].mean() for m in cand], tv)[0]
                out["tau"].setdefault(tcrit, {}).setdefault(c, []).append(float(tau))
        # sanity: the truth has the lowest error against itself
        out["noise"].setdefault("truth_lowest_truth_mse", []).append(
            bool(min(Ls[s], key=lambda m: Ls[s][m]["truth_mse"].mean()) == "truth"))
for tcrit in out["tau"]:
    out["tau"][tcrit] = {c: dict(median=float(np.median(v)), n=len(v), values=v) for c, v in out["tau"][tcrit].items()}
allk = list(out["per"])
out["n_pairs"] = len(allk)
out["n_seeds_min"] = min(out["per"][k]["n_seeds"] for k in allk) if allk else 0
for tk in TKEYS:
    cnt = {}
    for m in FOUR + OTHERS:
        ks = [k for k in allk if m in out["per"][k]["methods"]]
        cnt[m] = dict(n=len(ks), worse=sum(out["per"][k]["methods"][m][tk]["worse"] for k in ks),
                      better=sum(out["per"][k]["methods"][m][tk]["better"] for k in ks))
        cnt[m]["ns"] = cnt[m]["n"] - cnt[m]["worse"] - cnt[m]["better"]
    out["counts"][tk] = cnt
# seed noise of MAGIC's truth error: seed SE relative to the floor and to the gaps to the four systems
out["noise"]["magic_truth_mse_seed_cv_median"] = float(np.median(out["noise"].pop("magic_cv", [np.nan])))
fl = [out["per"][k]["methods"][m]["truth_mse"] for k in allk for m in FOUR if m in out["per"][k]["methods"]]
out["noise"]["four_vs_magic_min_ratio_gap_to_floor"] = float(min(-x["diff"] / x["floor"] for x in fl)) if fl else None
out["noise"]["truth_lowest_truth_mse"] = dict(n=len(out["noise"].get("truth_lowest_truth_mse", [])),
                                              n_true=int(sum(out["noise"].get("truth_lowest_truth_mse", []))))
c = out["counts"]["truth_mse"]
tm = out["tau"].get("truth_mse", {})
out["pred"]["a_four_worse_all_pairs"] = dict({m: "%d/%d" % (c[m]["worse"], c[m]["n"]) for m in FOUR},
                                             holds=bool(all(c[m]["worse"] == c[m]["n"] == 21 for m in FOUR)))
if tm:
    out["pred"]["b_tau"] = dict(raw=tm["raw"]["median"], u1=tm["u1"]["median"], u2=tm["u2"]["median"], n=tm["raw"]["n"],
                                holds=bool(abs(tm["raw"]["median"]) < 0.3 and tm["u1"]["median"] > 0.5
                                           and tm["u2"]["median"] > 0.5))
# re-ranked median ranks (34_rerank_truth.py), for each truth error
EXCL = {"truth", "truth_dm", "magic_dm_sink"}
rr = {}
for tk in TKEYS:
    ranks = {}
    for pair, v in out["per"].items():
        ms = sorted(m for m in v["methods"] if m not in EXCL)
        for key in ("raw", "u1", "u2", tk):
            vals = np.array([v["methods"][m][key]["value"] for m in ms])
            r = vals.argsort().argsort() + 1
            for m, ri in zip(ms, r):
                ranks.setdefault(m, {}).setdefault(key, []).append(int(ri))
    rows_ = {m: {key: float(np.median(ranks[m][key])) for key in ("raw", "u1", "u2", tk)} for m in ranks}
    for m in rows_:
        rows_[m]["first_on_primary"] = sum(r == 1 for r in ranks[m]["raw"])
        rows_[m]["first_on_truth"] = sum(r == 1 for r in ranks[m][tk])
    rr[tk] = dict(median_rank=rows_, order=sorted(rows_, key=lambda m: (rows_[m][tk], rows_[m]["u2"])))
out["rerank"] = rr
an = os.path.join(R, "out", "analysis")
os.makedirs(an, exist_ok=True)
json.dump(out, open(os.path.join(an, "l5_%s.json" % label), "w"), indent=1)

print("base", base, "pairs", len(allk), "min seeds", out["n_seeds_min"])
for tk in TKEYS:
    print("\n==", tk, "vs MAGIC v1.0.0: worse / better / n.s. of n")
    for m, v in out["counts"][tk].items():
        print("  %-14s %2d %2d %2d of %d" % (m, v["worse"], v["better"], v["ns"], v["n"]))
    t = out["tau"][tk]
    print("  median tau raw %.3f  u1 %.3f  u2 %.3f  (n=%d)" % (t["raw"]["median"], t["u1"]["median"], t["u2"]["median"],
                                                              t["raw"]["n"]))
    print("  median ranks (raw, u1, u2, truth):")
    for m in rr[tk]["order"]:
        r = rr[tk]["median_rank"][m]
        print("   %-14s %5.1f %5.1f %5.1f %5.1f" % (m, r["raw"], r["u1"], r["u2"], r[tk]))
print("\npred", json.dumps(out["pred"]))
print("noise", json.dumps(out["noise"]))
