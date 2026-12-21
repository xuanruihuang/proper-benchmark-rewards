"""Prereg L2 (notes/openproblems_denoise_prereg_limits.md): evaluate predictions (a) and (b) on the second
semi-synthetic model (sid suffix _ct) exactly as for the first model, and print the first model alongside as the
reference the paper's statements rest on. Scores are recomputed from out/bi/<sid>/<rid>.scores.json with
bi_analyse.load/overall (platform min-max over the 7 controls, mean of 13 scaled metrics); a configuration's value
is the mean over its 3 seeds; the truth is the better of truth_fe and truth_e (as in B1).

(a) imbalanced composition: over-corrected outputs score above the truth on the platform score. Over-corrected
    outputs: truth_bbsg (truth embedding + Station's batch-balanced graph; label-free, B1) and station_sota.
    Read as on the first model (where the paper's sentence rests on it): holds if in each of the 6 imbalanced
    configurations at least one of them scores above the truth; the count for each is reported too. (Fixed 12-15
    after reading the first model's numbers, before any second-model result existed.)
(b) station_sota beats ComBat on the platform score in >= half of the 12 configurations, and in every configuration
    where it does, its graph (U_graph, prereg primary; U_graph_top14 shown too) and its embedding (U_emb) are further
    from the truth than ComBat's.
Writes out/analysis/bi_l2_eval.json.  Usage: bi_l2_eval.py
"""
import os, sys, glob, json, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bi_analyse import load, overall, METRICS, OUT

BATCH_M = ["asw_batch", "kbet", "pcr", "graph_connectivity", "ilisi"]
OVER = ["truth_bbsg", "station_sota"]
REF = ["truth_bin", "scvi", "combat"]


def tables(model):
    sids = sorted(os.path.basename(p) for p in glob.glob(f"{OUT}/*") if os.path.isdir(p))
    pat = r".+_s\d+_(bal|imb)_\d+_ct$" if model == "ct" else r".+_s\d+_(bal|imb)_\d+$"
    t, cfgs = {}, {}
    for s in sids:
        if not re.match(pat, s):
            continue
        o = overall(load(s))
        if o is None:
            continue
        t[s] = o
        cfg = (s[:-3] if model == "ct" else s).rsplit("_", 1)[0]
        cfgs.setdefault(cfg, []).append(s)
    return t, cfgs


def evaluate(model):
    t, cfgs = tables(model)
    A, Bt = {}, {}
    for cfg, ss in sorted(cfgs.items()):
        if not all(all(r in t[s] for r in ("truth_fe", "truth_e", "combat", "station_sota")) for s in ss):
            print("incomplete", cfg, [s for s in ss]); continue
        ov = lambda s, r: t[s][r]["overall"] if r in t[s] else np.nan
        tr_seed = [max(ov(s, "truth_fe"), ov(s, "truth_e")) for s in ss]
        tbest = max(("truth_fe", "truth_e"), key=lambda r: np.mean([ov(s, r) for s in ss]))
        truth = max(np.mean([ov(s, "truth_fe") for s in ss]), np.mean([ov(s, "truth_e") for s in ss]))
        if "_imb" in cfg:
            row = dict(n_seeds=len(ss), truth=truth, truth_output=tbest)
            for r in OVER + REF:
                v = [ov(s, r) for s in ss]
                if np.any(np.isnan(v)):
                    continue
                d = np.array(v) - np.array(tr_seed)
                dm = {m: float(np.mean([t[s][r]["scaled"][m] - t[s][tbest]["scaled"][m] for s in ss])) for m in METRICS}
                row[r] = dict(score=float(np.mean(v)), diff=float(np.mean(v) - truth), above=bool(np.mean(v) > truth),
                              seeds_above=int((d > 0).sum()), diff_seed_sd=float(np.std(d, ddof=1)),
                              d_batch_metrics=float(sum(dm[m] for m in BATCH_M)),
                              d_bio_metrics=float(sum(dm[m] for m in METRICS if m not in BATCH_M)),
                              d_pcr=dm["pcr"], d_ilisi=dm["ilisi"],
                              top_gains=sorted(dm.items(), key=lambda kv: -kv[1])[:3],
                              top_losses=sorted(dm.items(), key=lambda kv: kv[1])[:3])
            A[cfg] = row
        U = lambda s, r, k: t[s][r]["U"].get(k, np.nan)
        st, cb = [ov(s, "station_sota") for s in ss], [ov(s, "combat") for s in ss]
        row = dict(station=float(np.mean(st)), combat=float(np.mean(cb)), wins=bool(np.mean(st) > np.mean(cb)),
                   seeds_win=int(sum(a > b for a, b in zip(st, cb))),
                   diff_seed_sd=float(np.std(np.array(st) - np.array(cb), ddof=1)))
        for k in ("graph", "graph_top14", "emb"):
            a, b = np.mean([U(s, "station_sota", k) for s in ss]), np.mean([U(s, "combat", k) for s in ss])
            row[f"U_{k}"] = [float(a), float(b)]
            row[f"further_{k}"] = bool(a < b)
            row[f"seeds_further_{k}"] = int(sum(U(s, "station_sota", k) < U(s, "combat", k) for s in ss))
        Bt[cfg] = row
    win = [c for c, v in Bt.items() if v["wins"]]
    both = [c for c in win if Bt[c]["further_graph"] and Bt[c]["further_emb"]]
    summ = dict(
        a={r: f"{sum(v[r]['above'] for v in A.values() if r in v)}/{sum(r in v for v in A.values())} imbalanced configs above the truth"
           for r in OVER + REF},
        a_any=f"{sum(any(v[r]['above'] for r in OVER) for v in A.values())}/{len(A)} imbalanced configs with an over-corrected output above the truth",
        a_holds=bool(len(A) == 6 and all(any(v[r]["above"] for r in OVER) for v in A.values())),
        b=f"Station > ComBat in {len(win)}/{len(Bt)} configs; graph and embedding both further from truth in "
          f"{len(both)}/{len(win)} of those (top14 further in {sum(Bt[c]['further_graph_top14'] for c in win)}/{len(win)})",
        b_holds=bool(len(Bt) == 12 and len(win) >= 6 and len(both) == len(win)))
    return dict(summary=summ, a=A, b=Bt, n_datasets=len(t))


def main():
    res = {m: evaluate(m) for m in ("gene", "ct")}
    json.dump(res, open("/data/hxr/openproblems_denoise/out/analysis/bi_l2_eval.json", "w"), indent=1)
    for m, r in res.items():
        print(f"===== model {m}: {r['n_datasets']} data sets")
        print(json.dumps(r["summary"], indent=1))
        for cfg, v in r["a"].items():
            print(f"(a) {cfg} truth {v['truth']:.4f} ({v['truth_output']})", "  ".join(
                f"{k} {v[k]['diff']:+.4f} [{v[k]['seeds_above']}/3, sd {v[k]['diff_seed_sd']:.4f}; batch {v[k]['d_batch_metrics']:+.2f} "
                f"bio {v[k]['d_bio_metrics']:+.2f} pcr {v[k]['d_pcr']:+.2f} ilisi {v[k]['d_ilisi']:+.2f}]"
                for k in OVER + REF if k in v))
        for cfg, v in r["b"].items():
            print(f"(b) {cfg} St {v['station']:.4f} CB {v['combat']:.4f} win {v['wins']} [{v['seeds_win']}/3, sd {v['diff_seed_sd']:.4f}]",
                  " ".join(f"U_{k} {v['U_' + k][0]:.3f}/{v['U_' + k][1]:.3f}[{v['seeds_further_' + k]}/3]"
                           for k in ("graph", "graph_top14", "emb")))


if __name__ == "__main__":
    main()
