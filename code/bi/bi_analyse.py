"""Analysis for prereg addendum five (batch integration truth test).
Platform overall score exactly as the Open Problems report: per data set x metric, min/max over the 7 control
methods, scaled = (v - min) / (max - min), missing -> 0, clipped to [0, 1], mean over the 13 metrics.
Reads /data/hxr/openproblems_denoise/out/bi/<sid>/<rid>.scores.json; writes out/analysis/bi_results.json.
B1: per configuration (base, sigma, composition; seed-averaged) is there a label-free transform of the truth whose
    overall score beats the truth (primary: the better of truth_fe / truth_e)? Prediction: >= 80% of configurations.
B2: station_sota and era_struct: overall > ComBat and U_graph < ComBat's. Prediction: >= 2/3 of configurations.
B3: Kendall tau between overall and U_emb / U_graph over published + AI methods, per configuration (descriptive).
B4: real data sets: does shrinking raise the overall score (descriptive).
Usage: bi_analyse.py            first model (data sets without suffix) -> out/analysis/bi_results.json (unchanged)
       bi_analyse.py ct         second model (prereg L2, sid suffix _ct) -> out/analysis/bi_results_ct.json
"""
import sys
import os, glob, json, re
import numpy as np
from scipy.stats import kendalltau

OUT = "/data/hxr/openproblems_denoise/out/bi"
METRICS = ["asw_batch", "asw_label", "cell_cycle_conservation", "isolated_label_asw", "kbet", "pcr", "ari", "nmi",
           "graph_connectivity", "isolated_label_f1", "ilisi", "clisi", "hvg_overlap"]
CONTROLS = ["no_integration", "no_integration_batch", "shuffle_integration", "shuffle_integration_by_batch",
            "shuffle_integration_by_cell_type", "embed_cell_types", "embed_cell_types_jittered"]
TRUTH_T = ["truth_shrink50", "truth_shrink80", "truth_shrink95", "truth_bbsg", "truth_bin"]
PUB = ["combat", "harmonypy", "scanorama", "bbknn", "scvi"]
AI = ["station_sota", "era_struct"]


def load(sid):
    runs = {}
    for f in glob.glob(f"{OUT}/{sid}/*.scores.json"):
        rid = os.path.basename(f)[:-len(".scores.json")]
        s = json.load(open(f))
        raw = {}
        for k, v in s.items():
            if k.startswith("U:") or k.endswith(":FAILED"):
                continue
            m = k.split(":", 1)[1]
            if m in METRICS:
                raw[m] = v
        runs[rid] = dict(raw=raw, U={k[2:]: v for k, v in s.items() if k.startswith("U:")})
    return runs


def overall(runs):
    if not all(c in runs for c in CONTROLS):
        return None
    lo, hi = {}, {}
    for m in METRICS:
        vals = [runs[c]["raw"].get(m) for c in CONTROLS]
        vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        lo[m], hi[m] = (min(vals), max(vals)) if vals else (np.nan, np.nan)
    res = {}
    for rid, r in runs.items():
        sc = {}
        for m in METRICS:
            v = r["raw"].get(m)
            if v is None or np.isnan(v) or not np.isfinite(hi[m] - lo[m]) or hi[m] == lo[m]:
                sc[m] = 0.0
            else:
                sc[m] = float(np.clip((v - lo[m]) / (hi[m] - lo[m]), 0, 1))
        res[rid] = dict(overall=float(np.mean([sc[m] for m in METRICS])), scaled=sc, raw=r["raw"], U=r["U"])
    return res


def main(model="gene"):
    sids = sorted(os.path.basename(p) for p in glob.glob(f"{OUT}/*") if os.path.isdir(p))
    sids = [s for s in sids if s.endswith("_ct") == (model == "ct")]
    table = {}
    for sid in sids:
        o = overall(load(sid))
        if o is not None:
            table[sid] = o
    semi = {s: v for s, v in table.items() if re.match(r".+_s\d+_(bal|imb)_\d+(_ct)?$", s)}
    configs = {}
    for s in semi:
        cfg = s[:-3].rsplit("_", 1)[0] + "_ct" if s.endswith("_ct") else s.rsplit("_", 1)[0]
        configs.setdefault(cfg, []).append(s)

    def avg(sids, rid, key="overall"):
        v = []
        for s in sids:
            r = table[s].get(rid)
            if r is None:
                return None
            v.append(r[key] if key == "overall" else r["U"].get(key, np.nan))
        return float(np.mean(v))

    B1, B2, B3 = {}, {}, {}
    for cfg, ss in sorted(configs.items()):
        t_fe, t_e = avg(ss, "truth_fe"), avg(ss, "truth_e")
        tt = {r: avg(ss, r) for r in TRUTH_T}
        if t_fe is not None and t_e is not None and all(v is not None for v in tt.values()):
            truth = max(t_fe, t_e)
            best = max(tt, key=tt.get)
            # rank of truth among all non-label outputs (controls reading labels excluded)
            labelfree = [r for r in table[ss[0]] if r not in ("embed_cell_types", "embed_cell_types_jittered",
                                                              "shuffle_integration_by_cell_type", "scanvi")]
            vals = {r: avg(ss, r) for r in labelfree}
            vals = {r: v for r, v in vals.items() if v is not None}
            order = sorted(vals, key=vals.get, reverse=True)
            B1[cfg] = dict(n_seeds=len(ss), truth_fe=t_fe, truth_e=t_e, transforms=tt, best_transform=best,
                           beats_truth=bool(tt[best] > truth), truth_rank=min(order.index("truth_fe"), order.index("truth_e")) + 1,
                           n_labelfree=len(order), top5=[(r, round(vals[r], 4)) for r in order[:5]])
        cb, cbU = avg(ss, "combat"), avg(ss, "combat", "graph")
        row = {}
        for a in AI:
            ao, aU = avg(ss, a), avg(ss, a, "graph")
            if None not in (cb, cbU, ao, aU):
                row[a] = dict(overall=ao, combat_overall=cb, U_graph=aU, combat_U_graph=cbU,
                              higher_overall=bool(ao > cb), lower_U_graph=bool(aU < cbU), both=bool(ao > cb and aU < cbU))
                for k in ("graph_top14", "graph_recall", "graph_degree", "emb"):   # supplementary readouts
                    row[a][k] = avg(ss, a, k); row[a]["combat_" + k] = avg(ss, "combat", k)
        if row:
            B2[cfg] = row
        meth = [m for m in PUB + AI if avg(ss, m) is not None]
        ov = [avg(ss, m) for m in meth]
        rec = dict(methods=meth, overall=ov)
        for key in ("emb", "graph", "graph_top14"):
            pairs = [(o, avg(ss, m, key)) for m, o in zip(meth, ov)]
            pairs = [(o, u) for o, u in pairs if u is not None and np.isfinite(u)]
            if len(pairs) >= 4:
                rec["tau_" + key] = float(kendalltau(*zip(*pairs)).statistic)
            rec["U_" + key] = [avg(ss, m, key) for m in meth]
        B3[cfg] = rec
    n1 = sum(v["beats_truth"] for v in B1.values())
    summary = {"B1": f"{n1}/{len(B1)} configurations: a label-free transform of the truth beats the truth"
                     f" (prediction >= 80%)"}
    for a in AI:
        k = [v[a]["both"] for v in B2.values() if a in v]
        h = [v[a]["higher_overall"] for v in B2.values() if a in v]
        summary["B2_" + a] = f"{sum(k)}/{len(k)} both (higher overall and lower U_graph than ComBat); " \
                             f"{sum(h)}/{len(h)} higher overall"
    real = {s: v for s, v in table.items() if s not in semi}
    B4 = {}
    for s, v in real.items():
        B4[s] = {r: round(v[r]["overall"], 4) for r in sorted(v, key=lambda r: -v[r]["overall"])}
    res = dict(summary=summary, B1=B1, B2=B2, B3=B3, B4=B4,
               per_run={s: {r: dict(overall=x["overall"], U=x["U"], raw=x["raw"]) for r, x in v.items()}
                        for s, v in table.items()})
    os.makedirs("/data/hxr/openproblems_denoise/out/analysis", exist_ok=True)
    fn = "bi_results_ct.json" if model == "ct" else "bi_results.json"
    json.dump(res, open(f"/data/hxr/openproblems_denoise/out/analysis/{fn}", "w"), indent=1)
    print(json.dumps(summary, indent=1))
    for cfg, v in B1.items():
        print(cfg, "truth_fe %.4f truth_e %.4f" % (v["truth_fe"], v["truth_e"]),
              {k: round(x, 4) for k, x in v["transforms"].items()}, "rank", v["truth_rank"], "/", v["n_labelfree"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gene")
