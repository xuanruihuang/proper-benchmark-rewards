"""Post hoc (12-15): re-ranked leaderboard on downsampled ground truth.

Accepted audits of the same kind give a ranked table of existing methods under the corrected evaluation (Li 2023,
Wenteler 2025, Gao 2024). The platform's own average is not usable for this (App. B: three read-count datasets carry
most of its spread), so we rank within each of the 21 dataset--depth pairs of the downsampled ground truth, where all
criteria and the truth are computed on the same data (values are means over 3 seeds, from out/analysis/icml.json,
E5.per), and report each method's median rank over the 21 pairs under the primary metric, U1, U2 and the error against
the truth (lower values are better for all four; rank 1 = best). The truth itself and the depth-mapped outputs are
excluded (the truth would rank first against itself; the depth map is a probe, not a method).
Writes out/analysis/rerank_truth.json and paper_icml/table_rerank_rows.tex.
Usage: 34_rerank_truth.py [icml.json]
"""
import os, sys, json
import numpy as np

ROOT = os.environ.get("OPD_ROOT", "/data/hxr/openproblems_denoise")
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "out", "analysis", "icml.json")
per = json.load(open(src))["E5"]["per"]
CRIT = [("raw", "primary"), ("u1", "U1"), ("u2", "U2"), ("truth_mse", "truth")]
EXCL = {"truth", "truth_dm", "magic_dm_sink"}
NAME = {"nd": "No denoising", "magic": "MAGIC v1.0.0", "magic_v11": "MAGIC v1.1", "knn": "$k$NN smoothing",
        "alra": "ALRA", "dca": "DCA", "cellmapper": "CellMapper", "pr39": "PR \\#39", "ttt": "TTT-Discover",
        "ttt_mse": "TTT-Discover, MSE-only mode", "evoduet": "EvoDuet", "simpletes": "SimpleTES", "aster": "Aster",
        "tusoai": "TusoAI"}
SEARCH = {"ttt", "ttt_mse", "evoduet", "simpletes", "aster", "tusoai"}

ranks = {}
for pair, v in per.items():
    ms = sorted(m for m in v["methods"] if m not in EXCL)
    for key, _ in CRIT:
        vals = np.array([v["methods"][m][key]["value"] for m in ms])
        r = vals.argsort().argsort() + 1
        for m, ri in zip(ms, r):
            ranks.setdefault(m, {}).setdefault(key, []).append(int(ri))
n_pairs = len(per)
rows = {m: {key: float(np.median(ranks[m][key])) for key, _ in CRIT} for m in ranks}
for m in rows:
    rows[m]["first_on_primary"] = sum(r == 1 for r in ranks[m]["raw"])
    rows[m]["first_on_truth"] = sum(r == 1 for r in ranks[m]["truth_mse"])
order = sorted(rows, key=lambda m: (rows[m]["truth_mse"], rows[m]["u2"]))
out = dict(n_pairs=n_pairs, n_methods=len(rows), median_rank=rows, order=order)
an = os.path.join(ROOT, "out", "analysis")
if os.path.isdir(an):
    json.dump(out, open(os.path.join(an, "rerank_truth.json"), "w"), indent=1)

def fmt(x):
    return ("%d" % x) if float(x).is_integer() else ("%.1f" % x)

lines = []
for m in order:
    r = rows[m]
    name = NAME.get(m, m) + ("$^\\dagger$" if m in SEARCH else "")
    lines.append("%s & %s & %s & %s & %s \\\\" % (name, fmt(r["raw"]), fmt(r["u1"]), fmt(r["u2"]), fmt(r["truth_mse"])))
tex = "\n".join(lines) + "\n"
here = os.path.dirname(os.path.abspath(__file__))
tp = os.path.join(here, "..", "paper_icml", "table_rerank_rows.tex")
if False:   # 12-17: the table is now written by 38_corrected_leaderboard.py (platform ranks next to the truth)
    open(tp, "w", newline="
").write(tex)
print(json.dumps({m: rows[m] for m in order}, indent=0)[:4000])
print(tex)
