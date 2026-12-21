"""Post hoc, 12-17: corrected leaderboard of the platform task by ranks, not by the scaled average (App. B says why the
scaled average is not used). Per platform dataset, rank 14 outputs (those of Table 2: no denoising, the conventional
methods, PR #39, the program-search systems) under the primary metric, U1 and U2 (seed means over the seeds all 14 have);
report the median rank over the 14 UMI datasets and over all 17. Writes out/analysis/corrected_leaderboard.json.
"""
import os, sys, json, glob
import numpy as np
import scipy.stats
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(R, "out", "runs")
READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
DS = sorted(d for d in os.listdir(RUNS) if not d.endswith("_v1"))
M = ["nd", "magic", "magic_v11", "knn", "alra", "dca", "cellmapper", "pr39", "ttt", "ttt_mse", "evoduet", "simpletes", "aster", "tusoai"]
assert len(DS) == 17
val, used = {}, {}
for d in DS:
    S = []
    for s in range(5):
        fs = [os.path.join(RUNS, d, "f0.9_s%d" % s, m + ".npz") for m in M]
        if all(os.path.exists(f) for f in fs):
            S.append(s)
    assert S, (d, [m for m in M if not os.path.exists(os.path.join(RUNS, d, "f0.9_s0", m + ".npz"))])
    used[d] = S
    for m in M:
        z = [np.load(os.path.join(RUNS, d, "f0.9_s%d" % s, m + ".npz")) for s in S]
        for c in ("raw", "u1", "u2"):
            val[d, m, c] = float(np.mean([q["full__" + c].mean() for q in z]))
rank = {(d, c): dict(zip(M, scipy.stats.rankdata([val[d, m, c] for m in M]))) for d in DS for c in ("raw", "u1", "u2")}
UMI = [d for d in DS if d not in READS]
out = dict(seeds=used)
for name, D in (("umi", UMI), ("all", DS), ("reads", sorted(READS))):
    out[name] = {m: {c: float(np.median([rank[d, c][m] for d in D])) for c in ("raw", "u1", "u2")} for m in M}
    out[name + "_better_than_magic"] = {m: {c: int(sum(val[d, m, c] < val[d, "magic", c] for d in D)) for c in ("raw", "u1", "u2")} for m in M}
    out[name + "_first"] = {c: {m: int(sum(rank[d, c][m] == 1 for d in D)) for m in M if any(rank[d, c][m] == 1 for d in D)} for c in ("raw", "u1", "u2")}
json.dump(out, open(os.path.join(R, "out", "analysis", "corrected_leaderboard.json"), "w"), indent=1)
for name in ("umi", "all"):
    print(name, out[name + "_first"])
    for m in sorted(M, key=lambda m: out[name][m]["raw"]):
        print("  %-11s" % m, out[name][m], out[name + "_better_than_magic"][m])
print({d: s for d, s in used.items()})

# Table 2 of the ICML paper: platform ranks (14 UMI datasets) next to the rank in error against the truth (21 pairs)
NAME = dict(nd="No denoising", magic="MAGIC v1.0.0", magic_v11="MAGIC v1.1", knn="$k$NN smoothing", alra="ALRA", dca="DCA",
            cellmapper="CellMapper", pr39="PR \\#39", ttt="TTT-Discover", ttt_mse="TTT-Discover, MSE only", evoduet="EvoDuet",
            simpletes="SimpleTES", aster="Aster", tusoai="TusoAI")
SEARCH = {"ttt", "ttt_mse", "evoduet", "simpletes", "aster", "tusoai"}
P = json.load(open(os.path.join(R, "out", "analysis", "icml.json")))["E5"]["per"].values()
T = {m: float(np.median([dict(zip(M, scipy.stats.rankdata([x["methods"][k]["truth_mse"]["value"] for k in M])))[m] for x in P])) for m in M}
fmt = lambda x: "%d" % x if float(x).is_integer() else "%.1f" % x
order = sorted(M, key=lambda m: (out["umi"][m]["u2"], out["umi"][m]["u1"]))
tex = "".join("%s%s & %s & %s & %s & %s \\\\\n" % ((NAME[m], "$^\\dagger$" if m in SEARCH else "") + tuple(fmt(v) for v in (*[out["umi"][m][c] for c in ("raw", "u1", "u2")], T[m]))) for m in order)
open(os.path.join(R, "out", "analysis", "table_rerank_rows.tex"), "w").write(tex)
print(tex)
