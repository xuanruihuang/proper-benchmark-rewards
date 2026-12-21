"""Step 3: pre-registered analysis (notes/openproblems_denoise_prereg.md sections 8-10).

Reads out/runs/<dataset>/f<frac>_s<seed>/<method>.npz and out/describe/*.json.
Writes out/analysis/*.json and *.tsv; prints the verdict tables.
"""
import os, sys, json, glob
import numpy as np
import scipy.stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

RUNS = os.path.join(opd.ROOT, "out", "runs")
OUT = os.path.join(opd.ROOT, "out", "analysis"); os.makedirs(OUT, exist_ok=True)
READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
CRIT = ["raw", "u1", "u2", "u2b"]
AI = ["ttt", "ttt_mse", "evoduet", "simpletes", "pr39", "aster"]
METHODS = ["nd", "magic", "magic_v11", "knn", "alra", "dca", "ttt", "ttt_mse", "evoduet", "simpletes", "pr39", "aster",
           "magic_dm_sink", "magic_dm_naive"]
rng = np.random.default_rng(0)
desc = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(opd.ROOT, "out", "describe", "*.json"))}


def load(d, frac, seed, m):
    f = os.path.join(RUNS, d, "f%.1f_s%d" % (frac, seed), m + ".npz")
    return dict(np.load(f)) if os.path.exists(f) else None


def seeds_for(d, frac):
    return sorted(int(p.split("_s")[1]) for p in os.listdir(os.path.join(RUNS, d)) if p.startswith("f%.1f_" % frac)) \
        if os.path.isdir(os.path.join(RUNS, d)) else []


def table(frac, test="full"):
    """T[d][m][c] = list over seeds of per-cell arrays; also perfect."""
    T = {}
    for d in opd.DATASETS:
        T[d] = {}
        for s in seeds_for(d, frac):
            for m in METHODS + ["perfect"]:
                z = load(d, frac, s, m)
                if z is None:
                    continue
                for c in CRIT:
                    k = "%s__%s" % (test, c)
                    if k in z:
                        T[d].setdefault(m, {}).setdefault(c, {})[s] = z[k]
    return T


def delta_norm(T, d, m, c, ref="magic"):
    """Delta'_c(m) per seed: [c(ref) - c(m)] / [c(nd) - c(perfect)]; seeds where all four exist."""
    try:
        S = sorted(set(T[d][m][c]) & set(T[d][ref][c]) & set(T[d]["nd"][c]) & set(T[d]["perfect"][c]))
    except KeyError:
        return np.array([])
    return np.array([(T[d][ref][c][s].mean() - T[d][m][c][s].mean()) /
                     (T[d]["nd"][c][s].mean() - T[d]["perfect"][c][s].mean()) for s in S])


def floor(T, d, a, b, c, nboot=1000):
    """Paired difference c(a) - c(b): mean over seeds, seed SE, cell-bootstrap SE on seed 0; floor = 2*max SE."""
    S = sorted(set(T[d][a][c]) & set(T[d][b][c]))
    diffs = np.array([T[d][a][c][s].mean() - T[d][b][c][s].mean() for s in S])
    se_seed = diffs.std(ddof=1) / np.sqrt(len(diffs)) if len(diffs) > 1 else np.nan
    s0 = S[0]
    dd = T[d][a][c][s0] - T[d][b][c][s0]
    idx = rng.integers(0, len(dd), (nboot, len(dd)))
    se_cell = dd[idx].mean(1).std(ddof=1)
    fl = 2 * np.nanmax([se_seed, se_cell])
    return float(diffs.mean()), float(se_seed), float(se_cell), float(fl)


def boot_ci(x, n=10000):
    x = np.asarray(x)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def verdict_block(T, dsets, m):
    """Pre-registered verdict for AI method m against magic on datasets dsets (prereg section 10)."""
    out = {}
    for c in CRIT:
        dn = {d: delta_norm(T, d, m, c) for d in dsets}
        dn = {d: v for d, v in dn.items() if len(v)}
        if not dn:
            continue
        per = {d: float(v.mean()) for d, v in dn.items()}
        mean, lo, hi = boot_ci(list(per.values()))
        win = lose = 0
        fl = {}
        for d in dn:
            mu, se_s, se_c, f = floor(T, d, "magic", m, c)  # magic - m > 0 means m better
            fl[d] = dict(diff=mu, se_seed=se_s, se_cell=se_c, floor=f)
            if mu > f:
                win += 1
            elif mu < -f:
                lose += 1
        out[c] = dict(per_dataset=per, mean=mean, ci=[lo, hi], median=float(np.median(list(per.values()))),
                      n=len(per), n_win=win, n_lose=lose, floors=fl)
    if "raw" in out and "u1" in out and "u2" in out:
        r = out["raw"]["mean"]

        def kind(c):
            o = out[c]
            if o["ci"][1] <= 0 and o["n_win"] <= o["n"] / 4:  # prereg: n_win <= 4 of 17 (<= 1/4 of datasets)
                return "disappears"
            if o["ci"][0] > 0 and o["mean"] >= 0.75 * r:
                return "retained"
            if o["ci"][0] > 0:
                return "partial"
            return "other"
        k1, k2 = kind("u1"), kind("u2")
        out["raw_replicates"] = bool(out["raw"]["mean"] > 0 and out["raw"]["ci"][0] > 0)
        out["verdict_u1"], out["verdict_u2"] = k1, k2
        out["verdict"] = k1 if k1 == k2 and k1 != "other" else "criteria_disagree"
        out["rho"] = {c: out[c]["mean"] / r if r != 0 else np.nan for c in ("u1", "u2", "u2b") if c in out}
    return out


def kendall_u1_u2(T, d):
    taus = []; same_sign = {}
    for s in sorted(T[d].get("magic", {}).get("u1", {})):
        ms = [m for m in METHODS if m in T[d] and s in T[d][m].get("u1", {}) and s in T[d][m].get("u2", {})]
        a = [T[d][m]["u1"][s].mean() for m in ms]; b = [T[d][m]["u2"][s].mean() for m in ms]
        taus.append(scipy.stats.kendalltau(a, b)[0])
        for m in AI:
            if m in ms:
                sg1 = np.sign(T[d]["magic"]["u1"][s].mean() - T[d][m]["u1"][s].mean())
                sg2 = np.sign(T[d]["magic"]["u2"][s].mean() - T[d][m]["u2"][s].mean())
                same_sign.setdefault(m, []).append(bool(sg1 == sg2))
    return taus, same_sign


def spearman_perm(x, y, n=10000):
    x = np.asarray(x); y = np.asarray(y)
    r = scipy.stats.spearmanr(x, y)[0]
    null = np.array([scipy.stats.spearmanr(x, rng.permutation(y))[0] for _ in range(n)])
    return float(r), float((null >= r).mean())


if __name__ == "__main__":
    res = {}
    T9 = table(0.9)
    all17 = [d for d in opd.DATASETS if "magic" in T9.get(d, {})]
    umi = [d for d in all17 if d not in READS]
    res["datasets_done_f0.9"] = all17
    res["seeds_f0.9"] = {d: seeds_for(d, 0.9) for d in all17}
    # per-dataset criterion means (seed-averaged)
    means = {d: {m: {c: float(np.mean([v.mean() for v in T9[d][m][c].values()])) for c in T9[d][m]}
                 for m in T9[d]} for d in all17}
    res["means_f0.9"] = means
    # verdicts
    res["verdicts_all"] = {m: verdict_block(T9, all17, m) for m in AI + ["magic_dm_sink", "magic_dm_naive", "knn",
                                                                            "alra", "dca", "magic_v11"]}
    res["verdicts_umi"] = {m: verdict_block(T9, umi, m) for m in AI}
    # U1 vs U2 concordance
    res["concordance"] = {d: dict(zip(["kendall_tau", "same_sign_vs_magic"], kendall_u1_u2(T9, d))) for d in all17}
    # depth-map recovery (8.5): fraction of magic->ttt raw gain recovered by magic_dm_sink
    rec = {}
    for d in all17:
        g_t = delta_norm(T9, d, "ttt", "raw"); g_dm = delta_norm(T9, d, "magic_dm_sink", "raw")
        if len(g_t) and len(g_dm):
            rec[d] = float(g_dm.mean() / g_t.mean()) if g_t.mean() != 0 else np.nan
    res["depthmap_recovery"] = rec
    # prediction one (8.2): F_d = Delta'_raw(ttt) - Delta'_U2(ttt) vs J/MSE_nd and s''
    pred = {}
    for c in ("u2", "u1"):
        F = {d: float(delta_norm(T9, d, "ttt", "raw").mean() - delta_norm(T9, d, "ttt", c).mean()) for d in all17}
        ds = [d for d in all17 if d in desc and np.isfinite(F[d])]
        pred[c] = dict(F=F,
                       spearman_J=spearman_perm([desc[d]["J_over_mse_nd"] for d in ds], [F[d] for d in ds]),
                       spearman_s=spearman_perm([desc[d]["s_test_median"] for d in ds], [F[d] for d in ds]),
                       spearman_J_umi=spearman_perm([desc[d]["J_over_mse_nd"] for d in ds if d not in READS],
                                                    [F[d] for d in ds if d not in READS]))
    res["prediction_one"] = pred
    # prediction two (8.3): depth curve on UMI datasets, train_frac 0.5
    QS = [("q0.025", 0.025), ("q0.050", 0.05), ("q0.100", 0.1), ("q0.250", 0.25), ("full", 0.5)]
    TQ = {lab: table(0.5, lab) for lab, _ in QS}
    curve = {}
    for d in umi:
        if not seeds_for(d, 0.5):
            continue
        row = {}
        for lab, q in QS:
            Tq = TQ[lab]
            row[lab] = {c: float(delta_norm(Tq, d, "ttt", c).mean()) for c in ("raw", "u1", "u2")}
            row[lab]["raw_values"] = {m: float(np.mean([v.mean() for v in Tq[d][m]["raw"].values()]))
                                      for m in ("nd", "magic", "ttt") if m in Tq[d]}
            if lab in ("q0.050", "full"):
                fl = {c: floor(Tq, d, "magic", "ttt", c) for c in ("raw", "u1", "u2")}
                row[lab]["floor"] = {c: fl[c][3] for c in fl}
                row[lab]["diff"] = {c: fl[c][0] for c in fl}  # magic - ttt; > 0 means ttt better
        qv = [q for _, q in QS]
        row["spearman_q_raw"] = float(scipy.stats.spearmanr(qv, [row[l]["raw"] for l, _ in QS])[0])
        row["sign_u1"] = [float(np.sign(row[l]["u1"])) for l, _ in QS]
        row["sign_u2"] = [float(np.sign(row[l]["u2"])) for l, _ in QS]
        curve[d] = row
    p2 = dict(n=len(curve))
    # (a) Spearman(q, Delta'_raw) < 0 on more than half of the UMI datasets
    p2["a_n_negative"] = sum(curve[d]["spearman_q_raw"] < 0 for d in curve)
    p2["a_holds"] = bool(p2["a_n_negative"] > len(curve) / 2)
    # (b) U1 and U2: among datasets where ttt - magic exceeds the floor at both q=0.05 and q=0.5, >= 80% same sign
    for c in ("u1", "u2"):
        ok = [d for d in curve if abs(curve[d]["q0.050"]["diff"][c]) > curve[d]["q0.050"]["floor"][c]
              and abs(curve[d]["full"]["diff"][c]) > curve[d]["full"]["floor"][c]]
        same = [d for d in ok if np.sign(curve[d]["q0.050"]["diff"][c]) == np.sign(curve[d]["full"]["diff"][c])]
        p2["b_" + c] = dict(n_resolved=len(ok), n_same=len(same), share=len(same) / len(ok) if ok else None,
                            sign_constant_all_q=sum(len(set(curve[d]["sign_" + c])) == 1 for d in curve))
    p2["b_holds"] = bool(all(p2["b_" + c]["share"] is not None and p2["b_" + c]["share"] >= 0.8 for c in ("u1", "u2")))
    # (c) raw sign agrees with U2 sign on more datasets at q=0.5 than at q=0.05
    agree = {lab: sum(np.sign(curve[d][lab]["diff"]["raw"]) == np.sign(curve[d][lab]["diff"]["u2"]) for d in curve)
             for lab in ("q0.050", "full")}
    p2["c_agree"] = agree
    p2["c_holds"] = bool(agree["full"] > agree["q0.050"])
    res["depth_curve"] = curve
    res["prediction_two"] = p2
    # prediction three (8.4): raw ttt gain at 0.9 vs 0.5 (full test), and the raw values of nd / magic / ttt
    T5 = TQ["full"]
    tf = {}
    for d in all17:
        if not seeds_for(d, 0.5):
            continue
        tf[d] = dict(f09=float(delta_norm(T9, d, "ttt", "raw").mean()), f05=float(delta_norm(T5, d, "ttt", "raw").mean()),
                     raw09={m: means[d][m]["raw"] for m in ("nd", "magic", "ttt") if m in means[d]},
                     raw05={m: float(np.mean([v.mean() for v in T5[d][m]["raw"].values()]))
                            for m in ("nd", "magic", "ttt") if m in T5[d]})
    res["train_frac"] = tf
    res["prediction_three"] = dict(n=len(tf), n_smaller_at_05=sum(v["f05"] < v["f09"] for v in tf.values()),
                                   n_umi=sum(d not in READS for d in tf),
                                   n_smaller_umi=sum(v["f05"] < v["f09"] for d, v in tf.items() if d not in READS))
    res["prediction_three"]["holds"] = bool(res["prediction_three"]["n_smaller_at_05"] > len(tf) / 2)
    # 8.5: depth-map recovery (median and dataset-bootstrap interval of the median) and entrywise r (seed 0)
    rv = [v for v in rec.values() if np.isfinite(v)]
    bm = np.median(np.asarray(rv)[rng.integers(0, len(rv), (10000, len(rv)))], axis=1)
    rr = {}
    for d in all17:
        f = os.path.join(opd.ROOT, "out", "rediscovery", "%s_ttt_s0.json" % d)
        if os.path.exists(f):
            rr[d] = json.load(open(f))["r_entry"]
    res["prediction_85"] = dict(recovery_median=float(np.median(rv)), recovery_ci=[float(np.percentile(bm, 2.5)),
                                float(np.percentile(bm, 97.5))], r_entry_median_s0=float(np.median(list(rr.values()))),
                                holds=bool(np.median(rv) >= 0.5 and np.median(list(rr.values())) >= 0.7))
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=1, default=float)
    # printout
    for m in AI:
        v = res["verdicts_all"][m]
        if "raw" not in v:
            continue
        print("%-10s raw %.3f [%.3f,%.3f] | u1 %.3f [%.3f,%.3f] win %d lose %d | u2 %.3f [%.3f,%.3f] win %d lose %d | %s" % (
            m, v["raw"]["mean"], *v["raw"]["ci"], v["u1"]["mean"], *v["u1"]["ci"], v["u1"]["n_win"], v["u1"]["n_lose"],
            v["u2"]["mean"], *v["u2"]["ci"], v["u2"]["n_win"], v["u2"]["n_lose"], v.get("verdict")))
    for m in AI:
        v = res["verdicts_umi"][m]
        if "raw" in v:
            print("UMI %-6s raw %.3f [%.3f,%.3f] | u1 %.3f [%.3f,%.3f] w%d l%d | u2 %.3f [%.3f,%.3f] w%d l%d | %s" % (
                m, v["raw"]["mean"], *v["raw"]["ci"], v["u1"]["mean"], *v["u1"]["ci"], v["u1"]["n_win"],
                v["u1"]["n_lose"], v["u2"]["mean"], *v["u2"]["ci"], v["u2"]["n_win"], v["u2"]["n_lose"], v.get("verdict")))
    print("seeds f0.9 for ttt:", {d: len(delta_norm(T9, d, "ttt", "raw")) for d in all17})
    for c in ("u2", "u1"):
        print("prediction one", c, "rho_J, p", res["prediction_one"][c]["spearman_J"], "rho_s, p",
              res["prediction_one"][c]["spearman_s"], "UMI rho_J, p", res["prediction_one"][c]["spearman_J_umi"])
        F = res["prediction_one"][c]["F"]
        print("   top5 F:", sorted(F, key=lambda d: -F[d])[:5], " bottom3:", sorted(F, key=lambda d: F[d])[:3])
    print("prediction two", json.dumps(res["prediction_two"], default=float))
    print("prediction three", json.dumps(res["prediction_three"], default=float))
    print("8.5", json.dumps(res["prediction_85"], default=float))
    print("concordance: median tau", float(np.nanmedian([t for d in all17 for t in res["concordance"][d]["kendall_tau"]])))
    for m in AI:
        ss = [x for d in all17 for x in res["concordance"][d]["same_sign_vs_magic"].get(m, [])]
        print("   same sign U1/U2 vs magic", m, sum(ss), "/", len(ss))
    for d in all17:
        print("%-28s" % d, " ".join("%s %+.3f" % (c, res["verdicts_all"]["ttt"][c]["per_dataset"].get(d, np.nan))
                                    for c in ("raw", "u1", "u2", "u2b") if c in res["verdicts_all"]["ttt"]),
              "| win/lose floors", {c: round(res["verdicts_all"]["ttt"][c]["floors"][d]["diff"] /
                                     res["verdicts_all"]["ttt"][c]["floors"][d]["floor"], 1) for c in ("raw", "u1", "u2")})
