"""Every number quoted in the Results and Discussion of the paper, as LaTeX macros.

Usage: 08_paper_numbers.py   (reads out/analysis/*.json and out/describe/*.json; writes out/analysis/numbers.tex)
Nothing is recomputed from raw outputs: the values are read from the files 03/05/06 and the depth-curve
scripts wrote, and only counted, ranked or formatted here.
"""
import os, sys, json, glob
import numpy as np
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # same as opd.ROOT, without importing anndata

A = os.path.join(ROOT, "out", "analysis")
J = lambda f: json.load(open(os.path.join(A, f)))
an, red, semi = J("analysis.json"), J("rediscovery_summary.json"), J("semisynth_summary.json")
v11c, p39c = J("magic_v11_depth_curve.json"), J("pr39_depth_curve.json")
desc = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "out", "describe", "*.json"))}
READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
FULLLEN = {"allen_brain_atlas", "mouse_hspc_nestorowa2016"}
NAME = {"allen_brain_atlas": "Allen brain", "mouse_hspc_nestorowa2016": "Mouse HSPC", "mouse_blood_olsson_labelled": "Mouse blood",
        "mouse_pancreas_atlas": "Mouse pancreas", "tabula_sapiens": "Tabula Sapiens", "tenx_1k_pbmc": "PBMC 1k",
        "immune_cells": "Immune cells", "zebrafish": "Zebrafish", "immune_cell_atlas": "Immune atlas",
        "tenx_5k_pbmc": "PBMC 5k", "dkd": "DKD", "pancreas": "Pancreas", "hcla": "HCLA", "tnbc_wu2021": "TNBC",
        "hypomap": "HypoMap", "cengen": "CeNGEN", "gtex_v9": "GTEx v9"}
DS = sorted(desc)
UMI = [d for d in DS if d not in READS]
means = an["means_f0.9"]
M = {}


def put(name, val):
    assert name not in M, name
    M[name] = val


def num(x, k=3, sign=False):
    s = ("%+." if sign else "%.") + str(k) + "f"
    return (s % x).replace("-", "−")


def ci(c, k=3):
    return num(c[0], k) + "–" + num(c[1], k)


def frac(a, b):
    return "%d/%d" % (a, b)


def resolved(block, c, dsets, sign):
    """count datasets where the criterion-c difference is resolved and has the given sign (+1 = method better)"""
    per, fl = block[c]["per_dataset"], block[c]["floors"]
    return sum(1 for d in dsets if d in per and abs(fl[d]["diff"]) > fl[d]["floor"] and np.sign(per[d]) == sign)


def names(ds):
    return ", ".join(NAME[d] for d in ds)


# ---------- Section 3: compression ----------
s = {d: desc[d]["s_test_median"] for d in DS}
fac = lambda x: np.log1p(x) / x
lo, hi = min(UMI, key=s.get), max(UMI, key=s.get)
put("sUmiLo", num(s[lo], 1)); put("sUmiLoName", NAME[lo]); put("sUmiHi", "%.0f" % s[hi]); put("sUmiHiName", NAME[hi])
put("facUmiLo", num(fac(s[hi]), 2)); put("facUmiHi", num(fac(s[lo]), 2))
put("pctUmiLo", "%.0f\\%%" % (100 * fac(s[hi]))); put("pctUmiHi", "%.0f\\%%" % (100 * fac(s[lo])))
put("sBlood", num(s["mouse_blood_olsson_labelled"], 1)); put("facBlood", num(fac(s["mouse_blood_olsson_labelled"]), 2))
put("sFullMax", num(max(s[d] for d in FULLLEN), 2))
put("testDepthFullMin", "{:,}".format(int(round(min(desc[d]["test_depth_median"] for d in FULLLEN), -3))).replace(",", "{,}"))
jr = [desc[d]["J_over_mse_nd"] for d in UMI]
put("JUmiLo", "%.0f\\%%" % (100 * min(jr))); put("JUmiHi", "%.0f\\%%" % (100 * max(jr)))
put("sCengen", "%.0f" % s["cengen"])
# s'' at q = 0.5 of the original depth (the deep held-out split): 10^4 / (0.5 * full depth)
sq = [1e4 / (0.5 * desc[d]["full_depth_median"]) for d in UMI]
put("sHalfLo", "%.0f" % min(sq)); put("sHalfHi", "%.0f" % max(sq))

# ---------- Section 3.1: two MAGIC versions ----------
v = an["verdicts_all"]["magic_v11"]
put("vElevenRawLose", frac(v["raw"]["n_lose"], v["raw"]["n"]))
put("vElevenRawLoseUmi", frac(resolved(v, "raw", UMI, -1), len(UMI)))
put("vElevenUoneWin", frac(v["u1"]["n_win"], v["u1"]["n"])); put("vElevenUtwoWin", frac(v["u2"]["n_win"], v["u2"]["n"]))
put("vElevenUoneUnres", str(v["u1"]["n"] - v["u1"]["n_win"] - v["u1"]["n_lose"]))
c = means["cengen"]
for m, key in (("nd", "Nd"), ("magic", "Magic"), ("magic_v11", "Eleven"), ("ttt", "Ttt")):
    for cr, ck in (("raw", "Raw"), ("u1", "Uone"), ("u2", "Utwo")):
        put("cen%s%s" % (key, ck), num(c[m][cr], 3 if cr == "raw" else 4))
best_u = {cr: min((mm for mm in c if mm not in ("perfect",)), key=lambda mm: c[mm][cr]) for cr in ("u1", "u2")}
assert best_u["u1"] == best_u["u2"] == "magic_v11", best_u
QS = ["q0.025", "q0.050", "q0.100", "q0.250", "full"]
cnt = {cr: 0 for cr in ("u1", "u2")}
for d in DS:
    for cr in cnt:
        if all(v11c[d][q][cr]["dnorm"] > 0 and abs(v11c[d][q][cr]["diff"]) > v11c[d][q][cr]["floor"] for q in QS):
            cnt[cr] += 1
put("vElevenCurveUone", frac(cnt["u1"], len(DS))); put("vElevenCurveUtwo", frac(cnt["u2"], len(DS)))
put("vElevenPancLo", num(v11c["pancreas"]["q0.025"]["raw"]["dnorm"], 2)); put("vElevenPancHi", num(v11c["pancreas"]["full"]["raw"]["dnorm"], 2))
n_raw_full = sum(1 for d in DS if v11c[d]["full"]["raw"]["dnorm"] < 0 and abs(v11c[d]["full"]["raw"]["diff"]) > v11c[d]["full"]["raw"]["floor"])
put("vElevenCurveRawFull", frac(n_raw_full, len(DS)))

# ---------- Section 3.2: depth curve predictions ----------
p2 = an["prediction_two"]
put("predA", frac(p2["a_n_negative"], p2["n"]))
assert p2["b_u1"]["sign_constant_all_q"] == p2["b_u2"]["sign_constant_all_q"]
put("predB", frac(p2["b_u1"]["sign_constant_all_q"], p2["n"]))
put("predCLo", frac(int(p2["c_agree"]["q0.050"]), p2["n"])); put("predCHi", frac(int(p2["c_agree"]["full"]), p2["n"]))
dc = an["depth_curve"]
put("cenCurveLo", num(dc["cengen"]["q0.025"]["raw"], 2, True)); put("cenCurveHi", num(dc["cengen"]["full"]["raw"], 2, True))
neg_full = sum(1 for d in dc if d in UMI and dc[d]["full"]["raw"] < 0)
put("tttRawNegFull", frac(neg_full, len([d for d in dc if d in UMI])))
worse_all = sum(1 for d in dc if d in UMI and all(dc[d][q][cr] < 0 for q in QS for cr in ("u1", "u2")))
put("tttCurveWorseAll", frac(worse_all, len([d for d in dc if d in UMI])))

# ---------- Section 3.3: semi-synthetic ----------
R = [r for r in semi["rows"] if r["umi"]]
put("semiN", str(len(R)))
put("semiTruthBehindMagic", frac(sum(r["truth_raw"] > r["magic_raw"] for r in R), len(R)))
put("semiTruthBehindTtt", frac(sum(r["truth_raw"] > r["ttt_raw"] for r in R), len(R)))
put("semiOrderRaw", frac(sum(r["ttt_raw"] < r["magic_raw"] < r["nd_raw"] for r in R), len(R)))
put("semiMagicBestTrue", frac(sum(r["magic_true_logmse"] < min(r["ttt_true_logmse"], r["nd_true_logmse"]) for r in R), len(R)))
put("semiTttBeatsMagicTrue", str(sum(r["ttt_true_logmse"] < r["magic_true_logmse"] for r in R)))
put("semiTttBehindNdTrue", str(sum(r["ttt_true_logmse"] > r["nd_true_logmse"] for r in R)))
for cr, ck in (("u1", "Uone"), ("u2", "Utwo")):
    agree = sum(np.sign(r["ttt_%s" % cr] - r["magic_%s" % cr]) == np.sign(r["ttt_true_logmse"] - r["magic_true_logmse"]) for r in R)
    put("semiAgree" + ck, frac(agree, len(R)))
g = [r for r in R if r["dataset"] == "cengen" and r["kind"] == "gamma"][0]
for k, kk in (("truth", "Truth"), ("magic", "Magic"), ("ttt", "Ttt"), ("nd", "Nd")):
    put("semiCen" + kk, num(g["%s_raw" % k], 3))

# ---------- Section 4: three tests ----------
su, sa = red["summary"]["umi14"], red["summary"]["all17"]
put("rdPassAll", frac(sa["n_pass"], sa["n"])); put("rdPassUmi", frac(su["n_pass"], su["n"]))
put("rdR", num(sa["median_r_entry"][0])); put("rdRci", ci(sa["median_r_entry"][1:]))
put("rdFrac", num(sa["median_frac"][0], 2)); put("rdFracci", ci(sa["median_frac"][1:], 2))
put("rdStack", num(sa["median_stack"][0], 4, True)); put("rdStackci", num(sa["median_stack"][1], 4, True) + " to " + num(sa["median_stack"][2], 4, True))
pdr = red["per_dataset"]
put("rdRUmiLo", num(min(pdr[d]["r_entry"] for d in UMI), 2)); put("rdRUmiHi", num(max(pdr[d]["r_entry"] for d in UMI), 2))
put("rdFracUmiLo", "%.0f\\%%" % (100 * min(pdr[d]["frac"] for d in UMI))); put("rdFracUmiHi", "%.0f\\%%" % (100 * max(pdr[d]["frac"] for d in UMI)))
seeds_same = all(len(set(pdr[d]["per_seed"]["r_entry"][i] >= 0.7 and pdr[d]["per_seed"]["frac"][i] >= 0.5 and pdr[d]["per_seed"]["stack"][i] > 0
                         for i in range(3))) == 1 for d in DS)
assert seeds_same
put("rdDOne", num(sa["d1_mean"][0])); put("rdDOneci", ci(sa["d1_mean"][1:]))
put("rdDTwo", num(sa["d2_mean"][0])); put("rdDTwoci", ci(sa["d2_mean"][1:]))
put("rdDOneExt", num(sa["d1_ext_mean"][0])); put("rdDOneExtci", num(sa["d1_ext_mean"][1]) + " to " + num(sa["d1_ext_mean"][2]))
put("rdDTwoExt", num(sa["d2_ext_mean"][0])); put("rdDTwoExtci", ci(sa["d2_ext_mean"][1:]))
put("rdCatBound", frac(sum(pdr[d]["c_hat"] >= 1.5 for d in DS), len(DS)))
om = red["other_methods"]
for m, key in (("evoduet", "Evo"), ("aster", "Aster"), ("simpletes", "Simple")):
    put("rd%sPass" % key, frac(om[m]["n_pass_umi"], om[m]["n_umi"]))
    fail = [d for d in UMI if not om[m]["rows"][d]["pass_"]]
    put("rd%sFail" % key, names(fail))
    if m == "simpletes":
        worse = sum(1 for d in fail if an["verdicts_all"]["simpletes"]["raw"]["per_dataset"][d] < 0)
        put("rdSimpleFailN", str(len(fail))); put("rdSimpleFailWorse", str(worse))

# ---------- Section 5: unbiased criteria ----------
t, tu = an["verdicts_all"]["ttt"], an["verdicts_umi"]["ttt"]
assert tu["raw"]["n"] == len(UMI)
assert tu["verdict"] == "disappears" and t["verdict"] == "criteria_disagree"
put("tttRawUmi", num(tu["raw"]["mean"])); put("tttRawUmici", ci(tu["raw"]["ci"]))
put("tttUoneUmi", num(-tu["u1"]["mean"])); put("tttUoneUmici", num(-tu["u1"]["ci"][1]) + "–" + num(-tu["u1"]["ci"][0]))
put("tttUtwoUmi", num(-tu["u2"]["mean"])); put("tttUtwoUmici", num(-tu["u2"]["ci"][1]) + "–" + num(-tu["u2"]["ci"][0]))
assert tu["u1"]["n_lose"] == tu["u2"]["n_lose"]
put("tttLoseUmi", frac(tu["u1"]["n_lose"], tu["u1"]["n"]))
conc = an["concordance"]
ss = [x for d in conc for x in conc[d]["same_sign_vs_magic"]["ttt"]]
put("tttSameSign", frac(sum(ss), len(ss)))
raw_better = sum(means[d]["ttt"]["raw"] < means[d]["magic_v11"]["raw"] for d in DS)
put("tttVsElevenRaw", frac(raw_better, len(DS)))
worse_umi = sum(all(means[d]["ttt"][cr] > means[d]["magic_v11"][cr] for cr in ("u1", "u2")) for d in UMI)
worse_all = sum(all(means[d]["ttt"][cr] > means[d]["magic_v11"][cr] for cr in ("u1", "u2")) for d in DS)
put("tttVsElevenUnbUmi", frac(worse_umi, len(UMI))); put("tttVsElevenUnbAll", frac(worse_all, len(DS)))
for m in ("evoduet", "aster"):
    assert an["verdicts_umi"].get(m, {}).get("verdict", "disappears") == "disappears", m
put("umiVerdictMethods", ", ".join(sorted(an["verdicts_umi"])))
VWORD = {"disappears": "the gain vanishes", "retained": "the gain is retained", "partial": "the gain is partly retained",
         "criteria_disagree": "no single verdict is given", "other": "no single verdict is given"}
put("verdictSimple", VWORD[an["verdicts_umi"]["simpletes"]["verdict"]])
put("kendallMed", num(np.median([x for d in conc for x in conc[d]["kendall_tau"]]), 2))

# ---------- Section 6: prediction ----------
p1 = an["prediction_one"]["u2"]
put("predRho", num(p1["spearman_J"][0], 2))
put("predP", "10^{-4}" if p1["spearman_J"][1] == 0 else num(p1["spearman_J"][1], 4))
put("predRhoS", num(p1["spearman_s"][0], 2))
F = p1["F"]
put("predRhoUmi", num(spearmanr([desc[d]["J_over_mse_nd"] for d in UMI], [F[d] for d in UMI])[0], 2))
top_pred = sorted(DS, key=lambda d: -desc[d]["J_over_mse_nd"])[:5]
top_obs = sorted(DS, key=lambda d: -F[d])[:5]
put("predTopPred", names(top_pred)); put("predTopObs", names(top_obs)); put("predTopOverlap", str(len(set(top_pred) & set(top_obs))))

# ---------- Discussion: PR #39 ----------
pv = an["verdicts_all"]["pr39"]
put("prRawLoseUmi", frac(resolved(pv, "raw", UMI, -1), len(UMI)))
assert pv["u1"]["n_win"] == pv["u2"]["n_win"]
put("prUnbWin", frac(pv["u1"]["n_win"], pv["u1"]["n"]))
for cr, ck in (("u1", "Uone"), ("u2", "Utwo")):
    put("prVsEleven" + ck, frac(sum(means[d]["pr39"][cr] < means[d]["magic_v11"][cr] for d in DS), len(DS)))
rel = [abs(means[d]["pr39"][cr] / means[d]["magic_v11"][cr] - 1) for d in DS for cr in ("u1", "u2")]
put("prVsElevenRel", "%.0f\\%%" % (100 * np.median(rel)))

out = os.path.join(A, "numbers.tex")
with open(out, "w", encoding="utf-8") as f:
    f.write("% generated by code/08_paper_numbers.py; do not edit\n")
    for k, val in M.items():
        assert k.isalpha(), k
        f.write("\\newcommand{\\n%s}{%s}\n" % (k[0].upper() + k[1:], val))
print(len(M), "macros ->", out)
for k, val in M.items():
    print(k, "=", val)
