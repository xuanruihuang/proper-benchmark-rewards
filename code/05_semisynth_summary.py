"""Summarise the semi-synthetic runs (prereg section 5, secondary truth) into out/analysis/semisynth_summary.json
and a printed table.

Pre-registered question: does the true expression itself (truth = p) rank behind MAGIC on the platform metric?
Also reported: the ordering of nd / magic / ttt under the platform metric (raw), the depth-converted criterion
(U2) and the true error (log1p CP10k of the denoised proportions against log1p(1e4 p)), per construction.
Primary set = UMI datasets (prereg); the three non-UMI datasets were run for the gamma construction too and are
reported separately.
"""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opd

NON_UMI = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
rows = []
for f in sorted(glob.glob(os.path.join(opd.ROOT, "out", "semisynth", "*.json"))):
    r = json.load(open(f))
    row = dict(dataset=r["dataset"], kind=r["kind"], umi=r["dataset"] not in NON_UMI,
               optimum_raw=r["optimum_raw"])
    for m in ("nd", "perfect", "truth", "magic", "ttt"):
        for k in ("raw", "u1", "u2", "true_logmse"):
            row["%s_%s" % (m, k)] = r[m][k]
    rows.append(row)


def order(row, crit):
    return ">".join(sorted(("nd", "magic", "ttt"), key=lambda m: row["%s_%s" % (m, crit)]))


summary = {}
for kind in ("knn", "gamma"):
    for umi in (True, False):
        R = [r for r in rows if r["kind"] == kind and r["umi"] == umi]
        if not R:
            continue
        key = "%s_%s" % (kind, "umi" if umi else "nonumi")
        s = dict(n=len(R),
                 truth_behind_magic_raw=sum(r["truth_raw"] > r["magic_raw"] for r in R),
                 truth_behind_ttt_raw=sum(r["truth_raw"] > r["ttt_raw"] for r in R),
                 ttt_beats_magic_raw=sum(r["ttt_raw"] < r["magic_raw"] for r in R),
                 ttt_beats_magic_u2=sum(r["ttt_u2"] < r["magic_u2"] for r in R),
                 ttt_beats_magic_u1=sum(r["ttt_u1"] < r["magic_u1"] for r in R),
                 ttt_beats_magic_true=sum(r["ttt_true_logmse"] < r["magic_true_logmse"] for r in R),
                 ttt_beats_nd_true=sum(r["ttt_true_logmse"] < r["nd_true_logmse"] for r in R),
                 magic_beats_nd_true=sum(r["magic_true_logmse"] < r["nd_true_logmse"] for r in R),
                 orders={c: {} for c in ("raw", "u1", "u2", "true_logmse")})
        for r in R:
            for c in s["orders"]:
                o = order(r, c)
                s["orders"][c][o] = s["orders"][c].get(o, 0) + 1
        summary[key] = s
out = os.path.join(opd.ROOT, "out", "analysis"); os.makedirs(out, exist_ok=True)
json.dump(dict(rows=rows, summary=summary), open(os.path.join(out, "semisynth_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
print("%-28s %-5s | %-27s | %-20s | %-20s | %-27s" % ("dataset", "kind", "raw truth/magic/ttt/nd", "U1 magic/ttt/nd",
                                                        "U2 magic/ttt/nd", "true err magic/ttt/nd"))
for r in rows:
    print("%-28s %-5s | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f | %.4f %.4f %.4f | %.4f %.4f %.4f" % (
        r["dataset"], r["kind"], r["truth_raw"], r["magic_raw"], r["ttt_raw"], r["nd_raw"],
        r["magic_u1"], r["ttt_u1"], r["nd_u1"], r["magic_u2"], r["ttt_u2"], r["nd_u2"],
        r["magic_true_logmse"], r["ttt_true_logmse"], r["nd_true_logmse"]))
