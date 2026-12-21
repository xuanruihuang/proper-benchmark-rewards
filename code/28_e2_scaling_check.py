"""Post hoc check (main session 12-12, after the E2 ranking was dropped): does each criterion's 17-dataset mean of
platform-scaled scores get dominated by a few datasets, and which ones?

Per criterion c in raw (primary metric), pois (platform reversed Poisson), u1, u2 and per dataset d (seed means):
  gap      = c(nd) - c(perfect), the platform's scaling denominator (relative to |c(nd)| as well)
  sd       = SD over methods of the scaled score (nd - c(m)) / gap
  share    = sd_d / sum_d sd_d, the dataset's share of the between-method spread of the 17-dataset mean
  tau      = Kendall tau over methods between the 17-dataset mean and the 14-UMI-dataset mean
Methods: every method present on all 17 datasets except perfect, magic_dm_naive, magic_dm_sink.
Usage: 28_e2_scaling_check.py   (writes out/analysis/e2_scaling_check.json, prints a table)
"""
import os, sys, json, glob
import numpy as np
import scipy.stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

R = opd.ROOT
RUNS = os.path.join(R, "out", "runs")
READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
UMI = [d for d in opd.DATASETS if d not in READS]
SKIP = {"perfect", "magic_dm_naive", "magic_dm_sink"}
pp = json.load(open(os.path.join(R, "out", "analysis", "perfect_pois.json")))


def load(d, s):
    out = {}
    for f in glob.glob(os.path.join(RUNS, d, "f0.9_s%d" % s, "*.npz")):
        z = np.load(f)
        m = os.path.basename(f)[:-4]
        out[m] = {c: float(z["full__" + c].mean()) for c in ("raw", "u1", "u2") if "full__" + c in z}
        if "platform_poisson_reversed" in z:
            out[m]["pois"] = float(z["platform_poisson_reversed"])
    return out


val = {}  # val[d][m][c] = list over seeds
for d in opd.DATASETS:
    p = os.path.join(RUNS, d)
    for s in sorted(int(x.split("_s")[1]) for x in os.listdir(p) if x.startswith("f0.9_")):
        L = load(d, s)
        pf = pp.get(d, {}).get(str(s))
        if pf is not None and "perfect" in L:
            L["perfect"]["pois"] = pf
        for m, v in L.items():
            for c, x in v.items():
                val.setdefault(d, {}).setdefault(m, {}).setdefault(c, []).append(x)
mean = {d: {m: {c: float(np.mean(x)) for c, x in v.items()} for m, v in M.items()} for d, M in val.items()}
methods = sorted(m for m in mean[opd.DATASETS[0]] if m not in SKIP and all(m in mean[d] for d in opd.DATASETS))

out = {"methods": methods, "criteria": {}}
for c in ("raw", "pois", "u1", "u2"):
    rows, sc = {}, {}
    for d in opd.DATASETS:
        M = mean[d]
        if c not in M["nd"] or c not in M["perfect"] or not all(c in M[m] for m in methods):
            continue
        gap = M["nd"][c] - M["perfect"][c]
        sc[d] = {m: (M["nd"][c] - M[m][c]) / gap for m in methods}
        x = np.array(list(sc[d].values()))
        rows[d] = dict(gap=gap, gap_rel=gap / abs(M["nd"][c]), sd=float(x.std()), min=float(x.min()), max=float(x.max()))
    tot = sum(r["sd"] for r in rows.values())
    for r in rows.values():
        r["share"] = r["sd"] / tot
    m17 = {m: np.mean([sc[d][m] for d in sc]) for m in methods}
    mu = {m: np.mean([sc[d][m] for d in sc if d in UMI]) for m in methods}
    tau = float(scipy.stats.kendalltau([m17[m] for m in methods], [mu[m] for m in methods])[0])
    out["criteria"][c] = dict(datasets=rows, n=len(rows), share_reads=sum(rows[d]["share"] for d in rows if d in READS),
                              tau_17_vs_umi=tau, mean17=m17, mean_umi=mu)

json.dump(out, open(os.path.join(R, "out", "analysis", "e2_scaling_check.json"), "w"), indent=1)
for c, o in out["criteria"].items():
    print("== %s  n=%d  reads' share of spread %.2f  tau(17 vs UMI) %.2f" % (c, o["n"], o["share_reads"], o["tau_17_vs_umi"]))
    for d, r in sorted(o["datasets"].items(), key=lambda t: -t[1]["share"]):
        print("  %-34s gap %+.3e rel %+.3e sd %9.3f share %.2f [%9.2f, %9.2f]%s" % (
            d, r["gap"], r["gap_rel"], r["sd"], r["share"], r["min"], r["max"], "  READS" if d in READS else ""))
