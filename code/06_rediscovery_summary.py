"""Summarise the three tests (prereg addendum section 1) and the shrink control (section 1b) into
out/analysis/rediscovery_summary.json and a printed table.

Section 1 rule (per dataset, mean over seeds 0-2 of ttt): r >= 0.7, frac >= 0.5 and stack > 0 all hold.
Dataset level: count (17 and 14 UMI), medians of r, frac, stack with a 10,000-resample bootstrap over datasets.
>= 3/4 of datasets -> "mostly from"; 1/2-3/4 -> "on most datasets"; below -> neither.

Section 1b rule (descriptive, fixed in the results file before seeds 1-2 were seen): the dataset-level paired
differences  d1 = r - r_shrink  and  d2 = pcorr(ttt, dm | shrink) - pcorr(ttt, shrink | dm)  (seed means) must both
have a 95% bootstrap interval > 0 to write "re-learned the depth rescaling". The interval is computed for the mean
paired difference (primary) and the median (reported alongside). The extended grid (shrink_ext, post hoc, seeds 1-2
only) is reported as sensitivity: if r_dm_shrink_ext is generally >= 0.95 the distinction carries no information.
Other AI methods (seed 0) are reported descriptively.
"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

NON_UMI = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
RD = os.path.join(opd.ROOT, "out", "rediscovery")
B = 10000


def load(d, m, s):
    f = os.path.join(RD, "%s_%s_s%d.json" % (d, m, s))
    return json.load(open(f)) if os.path.exists(f) else None


def boot(x, stat, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    v = stat(x[idx], axis=1)
    return [float(stat(x)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


KEYS = ["r_entry", "r_entry_window", "frac", "stack", "c_hat", "r_shrink", "frac_shrink",
        "pcorr_ttt_dm_given_shrink", "pcorr_ttt_shrink_given_dm", "r_dm_shrink"]
EXT = ["c_hat_ext", "r_shrink_ext", "frac_shrink_ext", "r_dm_shrink_ext",
       "pcorr_ttt_dm_given_shrink_ext", "pcorr_ttt_shrink_ext_given_dm"]

per = {}
for d in opd.DATASETS:
    R = [load(d, "ttt", s) for s in (0, 1, 2)]
    if any(r is None for r in R):
        print("missing ttt seeds for", d); continue
    row = {k: float(np.mean([r[k] for r in R])) for k in KEYS}
    row["per_seed"] = {k: [r[k] for r in R] for k in ("r_entry", "frac", "stack")}
    Rx = [r for r in R if "r_shrink_ext" in r]
    row["ext_seeds"] = [r["seed"] for r in Rx]
    for k in EXT:
        row[k] = float(np.mean([r[k] for r in Rx])) if Rx else None
    row["pass"] = bool(row["r_entry"] >= 0.7 and row["frac"] >= 0.5 and row["stack"] > 0)
    row["fails"] = [n for n, ok in (("r", row["r_entry"] >= 0.7), ("frac", row["frac"] >= 0.5),
                                    ("stack", row["stack"] > 0)) if not ok]
    row["pass_each_seed"] = [bool(r["r_entry"] >= 0.7 and r["frac"] >= 0.5 and r["stack"] > 0) for r in R]
    row["umi"] = d not in NON_UMI
    row["d1"] = row["r_entry"] - row["r_shrink"]
    row["d2"] = row["pcorr_ttt_dm_given_shrink"] - row["pcorr_ttt_shrink_given_dm"]
    if Rx:
        row["d1_ext"] = row["r_entry"] - row["r_shrink_ext"]
        row["d2_ext"] = row["pcorr_ttt_dm_given_shrink_ext"] - row["pcorr_ttt_shrink_ext_given_dm"]
    per[d] = row

summ = {}
for label, ds in (("all17", list(per)), ("umi14", [d for d in per if per[d]["umi"]])):
    n = len(ds); k = sum(per[d]["pass"] for d in ds)
    s = dict(n=n, n_pass=k, share=k / n,
             verdict="mostly" if k >= 0.75 * n else ("most_datasets" if k >= 0.5 * n else "neither"),
             failing={d: per[d]["fails"] for d in ds if not per[d]["pass"]})
    for key in ("r_entry", "frac", "stack"):
        s["median_" + key] = boot([per[d][key] for d in ds], np.median)
    for key in ("d1", "d2"):
        s[key + "_mean"] = boot([per[d][key] for d in ds], np.mean)
        s[key + "_median"] = boot([per[d][key] for d in ds], np.median)
    s["relearned_rule_mean"] = bool(s["d1_mean"][1] > 0 and s["d2_mean"][1] > 0)
    s["relearned_rule_median"] = bool(s["d1_median"][1] > 0 and s["d2_median"][1] > 0)
    dx = [d for d in ds if "d1_ext" in per[d]]
    if dx:
        s["ext_n"] = len(dx)
        s["d1_ext_mean"] = boot([per[d]["d1_ext"] for d in dx], np.mean)
        s["d2_ext_mean"] = boot([per[d]["d2_ext"] for d in dx], np.mean)
        rr = [per[d]["r_dm_shrink_ext"] for d in dx]
        s["r_dm_shrink_ext_median"] = float(np.median(rr))
        s["r_dm_shrink_ext_ge095"] = int(sum(v >= 0.95 for v in rr))
    rr = [per[d]["r_dm_shrink"] for d in ds]
    s["r_dm_shrink_median"] = float(np.median(rr)); s["r_dm_shrink_ge095"] = int(sum(v >= 0.95 for v in rr))
    summ[label] = s

other = {}
for m in ("evoduet", "simpletes", "pr39", "aster"):
    rows = {}
    for d in opd.DATASETS:
        r = load(d, m, 0)
        if r is None:
            continue
        gain = r["raw"]["magic"] - r["raw"]["ttt"] if "ttt" in r["raw"] else None
        rows[d] = dict(r=r["r_entry"], frac=r["frac"], stack=r["stack"], raw=r["raw"],
                       pass_=bool(r["r_entry"] >= 0.7 and r["frac"] >= 0.5 and r["stack"] > 0),
                       r_shrink=r["r_shrink"])
    other[m] = dict(n=len(rows), n_pass=sum(v["pass_"] for v in rows.values()),
                    n_pass_umi=sum(v["pass_"] for d, v in rows.items() if d not in NON_UMI),
                    n_umi=sum(d not in NON_UMI for d in rows),
                    median_r=float(np.median([v["r"] for v in rows.values()])) if rows else None,
                    median_frac=float(np.median([v["frac"] for v in rows.values()])) if rows else None,
                    missing=[d for d in opd.DATASETS if d not in rows], rows=rows)

out = os.path.join(opd.ROOT, "out", "analysis"); os.makedirs(out, exist_ok=True)
json.dump(dict(per_dataset=per, summary=summ, other_methods=other),
          open(os.path.join(out, "rediscovery_summary.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
print("%-28s %6s %6s %6s %8s %5s %6s %6s %6s %6s %6s | %s" % ("dataset", "r", "r_w", "frac", "stack", "c", "r_s",
      "frac_s", "pdm|s", "ps|dm", "rdm_s", "pass/seeds"))
for d, r in per.items():
    print("%-28s %6.3f %6.3f %6.2f %+8.4f %5.2f %6.3f %6.2f %6.2f %6.2f %6.3f | %s %s" % (
        d, r["r_entry"], r["r_entry_window"], r["frac"], r["stack"], r["c_hat"], r["r_shrink"], r["frac_shrink"],
        r["pcorr_ttt_dm_given_shrink"], r["pcorr_ttt_shrink_given_dm"], r["r_dm_shrink"], r["pass"],
        r["pass_each_seed"]))
print("ext (seeds 1-2):")
for d, r in per.items():
    if r["c_hat_ext"] is not None:
        print("%-28s c_ext %.2f r_s_ext %.3f frac_s_ext %.2f rdm_s_ext %.3f pcorr %.2f %.2f" % (
            d, r["c_hat_ext"], r["r_shrink_ext"], r["frac_shrink_ext"], r["r_dm_shrink_ext"],
            r["pcorr_ttt_dm_given_shrink_ext"], r["pcorr_ttt_shrink_ext_given_dm"]))
for m, o in other.items():
    print(m, "n", o["n"], "pass", o["n_pass"], "umi pass", o["n_pass_umi"], "/", o["n_umi"],
          "median r %.3f frac %.2f" % (o["median_r"], o["median_frac"]), "missing", o["missing"])
    for d, v in o["rows"].items():
        print("   %-28s r %.3f frac %6.2f stack %+.4f magic %.4f %s %.4f dm %.4f" % (
            d, v["r"], v["frac"], v["stack"], v["raw"]["magic"], m, v["raw"].get("ttt", float("nan")),
            v["raw"]["dm"]))
