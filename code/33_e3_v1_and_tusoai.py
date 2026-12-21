"""E3 completion (notes/openproblems_denoise_e3_completion.md, plan committed 12-12 before reading results).
Reads out/rediscovery/*.json and applies the E3 rule of 21_icml_analysis.py (seeds 0-2 averaged; r_entry >= 0.7,
frac >= 0.5, stack > 0) to (a) the three v1.0 datasets for every method, (b) TusoAI on the 17 platform datasets.
Read-only apart from writing out/analysis/e3_completion.json.
Usage: 33_e3_v1_and_tusoai.py   (run from the project root on the server)
"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, "code")
import opd

V1 = ["pancreas_v1", "pbmc_v1", "tms_lung_v1"]
UMI = set(opd.DATASETS) - {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
t = {}
for f in glob.glob("out/rediscovery/*.json"):
    j = json.load(open(f))
    if j["seed"] in (0, 1, 2):
        t.setdefault(j["method"], {}).setdefault(j["dataset"], {})[j["seed"]] = (j["r_entry"], j["frac"], j["stack"])


def verdict(v):
    m = np.mean(np.array(list(v.values())), 0)
    each = {bool(x[0] >= 0.7 and x[1] >= 0.5 and x[2] > 0) for x in v.values()}
    return dict(r=float(m[0]), frac=float(m[1]), stack=float(m[2]), passed=bool(m[0] >= 0.7 and m[1] >= 0.5 and m[2] > 0),
                same_on_all_seeds=len(each) == 1, n_seeds=len(v))


out = {"v1": {}, "tusoai_platform": {}}
print("== v1.0 datasets (pancreas = search set; PBMC, lung = reported sets)")
for m in sorted(t):
    row = {d: verdict(t[m][d]) for d in V1 if d in t[m] and len(t[m][d]) == 3}
    out["v1"][m] = row
    print("  %-10s " % m + "  ".join("%s: %s r %.2f frac %.2f%s" % (d.replace("_v1", ""), "PASS" if v["passed"] else "fail", v["r"], v["frac"],
                                                                   "" if v["same_on_all_seeds"] else " (seeds differ)") for d, v in row.items()))
if "tusoai" in t:
    full = {d: verdict(v) for d, v in t["tusoai"].items() if d in opd.DATASETS and len(v) == 3}
    out["tusoai_platform"] = dict(per_dataset=full, n_datasets=len(full), n_pass=sum(v["passed"] for v in full.values()),
                                  n_pass_umi=sum(v["passed"] for d, v in full.items() if d in UMI),
                                  n_umi=sum(d in UMI for d in full),
                                  r_median=float(np.median([v["r"] for v in full.values()])) if full else None,
                                  frac_median=float(np.median([v["frac"] for v in full.values()])) if full else None,
                                  consistent_over_seeds=sum(v["same_on_all_seeds"] for v in full.values()))
    print("== TusoAI on platform datasets:", {k: v for k, v in out["tusoai_platform"].items() if k != "per_dataset"})
json.dump(out, open("out/analysis/e3_completion.json", "w"), indent=1)
