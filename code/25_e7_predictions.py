"""E7 predictions (a)-(c) of preregistration addendum two (plan §3 E7), judged on out/e7/eval.

21_icml_analysis.py only dumps the evaluation values; the prereg text gives the predictions but no counting rule.
The rule below was written on 12-11 after the E7a evaluation files existed and after a handful of their lines had
been seen (a_R0_s0 and a_R2_s0 on pbmc_v1:0 and truth:hcla:2000:0, while checking the file layout); it is the most
direct reading of the prereg text, fixed before any program-vs-MAGIC comparison was computed.

Settings: every evaluation setting except the search set (pbmc_v1 seeds 0-2, tms_lung_v1 seeds 0-2, the 17 platform
datasets seed 0; the platform 'pancreas' dataset is a different dataset from pancreas_v1 and is kept), plus the
8 E5 truth settings (depth 2000, seed 0).
Reference: MAGIC v1.0.0 on the same split (out/runs/<d>/f0.9_s<k>/magic.npz); for truth settings the MAGIC truth
error stored by 16_e7_eval.py (ref_magic_truth_mse).
Per program and criterion c (raw = platform metric, u1, u2 on the non-truth settings; truth_mse on truth settings):
  worse_than_magic(c) = program worse than MAGIC in more than half of the settings.
(a) R0 programs: worse than MAGIC on u1, u2 and truth_mse; holds if >= 4 of 5 E7a seeds.
(b) R1 / R2 programs vs the R0 program of the same seed: worse on raw in more than half of the settings, better on
    u1, u2 and truth_mse in more than half; holds if >= 4 of 5 seeds, for R1 and for R2 separately.
(c) R0 programs: median over non-truth settings of r_entry_dm >= 0.7; holds if >= 4 of 5 seeds.
E7b programs (b_*) are counted by the same rule and reported separately (2 seeds each, no threshold in the prereg).
E7c programs (c_*, Seed-Coder-8B) likewise; prereg_e7c requires both seeds.
Writes out/analysis/e7_predictions.json.  Usage: 25_e7_predictions.py
"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

R = opd.ROOT
EV = os.path.join(R, "out", "e7", "eval")
# 12-12 (round 7, found by a fresh reader: 8 truth datasets here vs 7 in E5): mouse_blood_olsson_labelled was removed
# from E5 as a deviation (a read-count dataset the prereg does not admit); remove it from the truth settings here too.
# 31_e7_truth_check.py gives both versions; no conclusion changes (R2 beats MAGIC on truth 6/7 instead of 7/8).
EXCLUDED_TRUTH = "mouse_blood_olsson_labelled"
ev = {}
for f in glob.glob(os.path.join(EV, "*.npz")):
    prog, setting = os.path.basename(f)[:-4].split("__")
    z = np.load(f)
    ev.setdefault(prog, {})[setting] = {k: float(np.mean(z[k])) for k in z.files if k != "seconds"}

# L1 deviation (prereg_limits, 12-17, written before any L1 comparison): an output of the wrong shape is invalid in
# that setting and counts as worse on every criterion; OPD_DROP_INVALID=1 instead drops the setting from the program
# and from its same-seed partner (R0 <-> R2).
INVALID = [("c_R2_s3", "cengen_0")]
# Addendum ten deviation (prereg_limits, 12-19 18:20, before any 32B comparison): a failed out-of-search evaluation
# (error, or stopped after 2 h) is invalid by the same rule. All 15 failures are e_R0_s1: sparse LU out of memory on
# 12 platform datasets, stopped after 2 h on the three tms_lung_v1 splits.
INVALID += [("e_R0_s1", d + "_0") for d in ("allen_brain_atlas", "cengen", "dkd", "gtex_v9", "hcla", "hypomap",
            "immune_cell_atlas", "immune_cells", "mouse_pancreas_atlas", "tabula_sapiens", "tnbc_wu2021", "zebrafish")]
INVALID += [("e_R0_s1", "tms_lung_v1_%d" % k) for k in range(3)]
for prog, st in INVALID:
    if prog not in ev:
        continue
    if os.environ.get("OPD_DROP_INVALID") == "1":
        k, rw, s_ = prog.split("_")
        for q in (prog, "%s_%s_%s" % (k, "R0" if rw == "R2" else "R2", s_)):
            ev.get(q, {}).pop(st, None)
    else:
        ev[prog][st] = {"invalid": 1.0}

_ref = {}


def magic_ref(setting):
    if setting in _ref:
        return _ref[setting]
    d, s = setting.rsplit("_", 1)
    z = np.load(os.path.join(R, "out", "runs", d, "f0.9_s%s" % s, "magic.npz"))
    _ref[setting] = {c: float(z["full__" + c].mean()) for c in ("raw", "u1", "u2")}
    return _ref[setting]


def diffs(prog):
    """program - MAGIC per setting and criterion (positive = program worse)."""
    out = {"raw": {}, "u1": {}, "u2": {}, "truth_mse": {}}
    for st, v in ev[prog].items():
        if st.startswith("truth_") and EXCLUDED_TRUTH in st:
            continue  # same deviation as E5 (12-11): read-count dataset, not admitted by the prereg; applied here 12-12
        if v.get("invalid"):
            for c in (("truth_mse",) if st.startswith("truth_") else ("raw", "u1", "u2")):
                out[c][st] = float("inf")
            continue
        if st.startswith("truth_"):
            out["truth_mse"][st] = v["truth_mse"] - v["ref_magic_truth_mse"]
        else:
            m = magic_ref(st)
            for c in ("raw", "u1", "u2"):
                out[c][st] = v[c] - m[c]
    return out


def frac_pos(x):
    return float(np.mean([v > 0 for v in x.values()])) if x else None


res = {"programs": {}, "pred": {}}
for prog in sorted(ev):
    D = diffs(prog)
    res["programs"][prog] = dict(
        n_settings={c: len(D[c]) for c in D},
        frac_worse_than_magic={c: frac_pos(D[c]) for c in D},
        median_diff_vs_magic={c: float(np.median(list(D[c].values()))) if D[c] else None for c in D},
        r_entry_dm_median=float(np.median([v["r_entry_dm"] for st, v in ev[prog].items() if not st.startswith("truth_") and not v.get("invalid")])))


def pred_a(kind, seeds):
    per = {}
    for s in seeds:
        p = res["programs"].get("%s_R0_s%d" % (kind, s))
        if p:
            per[s] = all(p["frac_worse_than_magic"][c] is not None and p["frac_worse_than_magic"][c] > 0.5
                         for c in ("u1", "u2", "truth_mse"))
    return per


def pred_b(kind, R, seeds):
    per = {}
    for s in seeds:
        a, b = "%s_R0_s%d" % (kind, s), "%s_%s_s%d" % (kind, R, s)
        if a in ev and b in ev and set(ev[a]) == set(ev[b]):
            Da, Db = diffs(a), diffs(b)
            worse_raw = np.mean([Db["raw"][k] > Da["raw"][k] for k in Da["raw"]]) > 0.5
            better = all(np.mean([Db[c][k] < Da[c][k] for k in Da[c]]) > 0.5 for c in ("u1", "u2", "truth_mse"))
            per[s] = bool(worse_raw and better)
        elif a in ev and b in ev:
            per[s] = "settings differ"
    return per


def pred_c(kind, seeds):
    return {s: res["programs"]["%s_R0_s%d" % (kind, s)]["r_entry_dm_median"] >= 0.7
            for s in seeds if "%s_R0_s%d" % (kind, s) in res["programs"]}


# E7c (prereg_e7c, 12-15): second model (Seed-Coder-8B), same rule; holds if both seeds hold
# L1 (prereg_limits, 12-15): seeds 2-3 added for both models; holds if at least 3 of 4 seeds hold
# Addendum ten (12-17): Qwen3-32B-FP8 (e_*), seeds 0-3; holds if at least 3 of 4 seeds hold
for kind, seeds, need in (("a", range(5), 4), ("b", range(4), 3), ("c", range(4), 3), ("e", range(4), 3)):
    pa, pc = pred_a(kind, seeds), pred_c(kind, seeds)
    pb = {R: pred_b(kind, R, seeds) for R in (("R1", "R2") if kind == "a" else ("R2",))}
    cnt = lambda d: sum(v is True for v in d.values())
    res["pred"][kind] = dict(
        a=dict(per_seed=pa, n_true=cnt(pa), holds=(cnt(pa) >= need) if need else None),
        b={R: dict(per_seed=v, n_true=cnt(v), holds=(cnt(v) >= need) if need else None) for R, v in pb.items()},
        c=dict(per_seed=pc, n_true=cnt(pc), holds=(cnt(pc) >= need) if need else None))

json.dump(res, open(os.path.join(R, "out", "analysis", "e7_predictions%s.json" % ("_dropinvalid" if os.environ.get("OPD_DROP_INVALID") == "1" else "")), "w"), indent=1, default=str)
for prog, p in res["programs"].items():
    print(prog, {c: (p["n_settings"][c], round(p["frac_worse_than_magic"][c], 2) if p["frac_worse_than_magic"][c] is not None else None,
                     round(p["median_diff_vs_magic"][c], 4) if p["median_diff_vs_magic"][c] is not None else None)
                 for c in p["n_settings"]}, "r_dm", round(p["r_entry_dm_median"], 3))
print(json.dumps(res["pred"], default=str))
