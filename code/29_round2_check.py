"""Round 2 (evidence) of the revision order: recompute, from the result files, every number the ICML main text uses
for a step of the story, and print the claim next to what the files say. Read-only.
Usage: 29_round2_check.py   (run from the project root on the server)
"""
import json, os
import numpy as np

A = "out/analysis"
icml = json.load(open(os.path.join(A, "icml.json")))
e7 = json.load(open(os.path.join(A, "e7_predictions.json")))
zb = json.load(open(os.path.join(A, "zero_baseline.json")))
bi = json.load(open(os.path.join(A, "bi_results.json")))
sld = json.load(open("out/sld/sld_analysis.json"))
V1 = ["pancreas_v1", "pbmc_v1", "tms_lung_v1"]


def line(step, claim, got):
    print("[%s] %s\n      files: %s" % (step, claim, got))


# ---- step 1: the primary metric is improper ----
beats = {d: [s["zero_beats_magic"] for s in v.values()] for d, v in zb.items()}
allseeds = [d for d, b in beats.items() if all(b)]
anyseed = [d for d, b in beats.items() if any(b)]
valid = {d: [s["ttt_valid"] for s in zb[d].values()] for d in allseeds}
line(1, "all-zero beats MAGIC v1.0.0 on 5 of 20 datasets, every seed; passes validity on all five",
     "beats on every seed: %s (%d/%d); on some seed: %d; ttt_valid on those: %s" % (
         allseeds, len(allseeds), len(zb), len(anyseed), {d: all(v) for d, v in valid.items()}))

E5 = icml["E5"]
rel = {}
for cell, R in E5["per"].items():
    t = R["methods"]["truth"]["raw"]
    magic = t["value"] + t["diff"]  # diff = magic - truth (positive: truth better)
    rel[cell] = (t["value"] - magic) / magic
for dep in ("1000", "2000", "5000"):
    v = [rel[c] for c in rel if c.endswith("|" + dep)]
    line(1, "truth loses to MAGIC on L_prim by 27-79%% at 1000, 4-23%% at 5000 (depth %s)" % dep,
         "%.0f%% to %.0f%% (n=%d)" % (100 * min(v), 100 * max(v), len(v)))
line(1, "truth loses to MAGIC on L_prim in 21 of 21 cells", E5["pred"]["c"])
line(1, "depth-mapped truth beats truth in 19 of 19 cells", E5["truth_dm_beats_truth_on_raw"])

# ---- step 2: the gains are the shrinkage ----
for m in ("ttt", "evoduet", "aster", "simpletes", "pr39"):
    r = icml["E3"][m]
    line(2, "three diagnostics hold for %s (paper: ttt 14/17 all UMI, r 0.91, frac 1.03; evoduet 12; aster 9; simpletes 9; pr39 0, r 0.04)" % m,
         "n_pass %d/%d, umi %d/%d, r_median %.2f, frac_median %.2f, consistent over seeds %d" % (
             r["n_pass"], r["n_datasets"], r["n_pass_umi"], r["n_umi"], r["r_median"], r["frac_median"],
             r["consistent_over_seeds"]))

# ---- step 3: gains reverse under proper criteria and against truth ----
C = icml["E1"]["compare"]
for m in ("ttt", "evoduet", "simpletes", "aster", "tusoai"):
    ok = {c: [C[m][c][d]["win" if c == "raw" else "lose"] for d in V1 if d in C[m][c]] for c in ("raw", "u1", "u2")}
    line(3, "%s wins significantly on L_prim and loses on U1 and U2 on all three v1 datasets" % m,
         {c: "%d/%d" % (sum(v), len(v)) for c, v in ok.items()})
for m in ("magic_v11", "dca", "cellmapper"):
    ok = {c: [C[m][c][d]["lose" if c == "raw" else "win"] for d in V1 if d in C[m][c]] for c in ("raw", "u1", "u2")}
    line(3, "%s beats MAGIC on U1 and U2, loses on L_prim" % m, {c: "%d/%d" % (sum(v), len(v)) for c, v in ok.items()})
pa = icml["E1"]["pred_a"]["values"]
line(3, "Poisson half contributes < 8% of TTT's gain", {d: "max %.3f" % max(v.values()) for d, v in pa.items()})
line(3, "TTT error vs truth significantly larger than MAGIC's in 21 of 21 cells", E5["pred"]["a"])
v11 = [R["methods"]["magic_v11"]["truth_mse"]["better"] for R in E5["per"].values()]
line(3, "MAGIC v1.1 better than MAGIC v1.0.0 vs truth in all 21", "%d/%d" % (sum(v11), len(v11)))
tau = E5["tau"]
line(3, "median Kendall tau with truth error over 63 cells: L_prim -0.09, U1 0.79, U2 0.60; KL -0.09, 0.89, 0.56",
     {k: {c: (round(tau[k][c]["median"], 3), tau[k][c]["n"]) for c in ("raw", "u1", "u2")} for k in tau})
gc = [(R["methods"]["ttt"]["genecorr"], R["methods"]["magic"]["genecorr"]) for R in E5["per"].values()]
line(3, "TTT gene-gene correlation agreement median 0.87, below MAGIC in 19 of 21",
     "median %.3f, below MAGIC %d/%d" % (np.median([a for a, b in gc]), sum(a < b for a, b in gc), len(gc)))
E6 = icml["E6"]
line(3, "kNN accuracy lung ttt/magic/nd 0.912/0.942/0.948; pancreas 0.961/0.978/0.972",
     {d: [round(E6[d][m]["acc"], 3) for m in ("ttt", "magic", "nd")] for d in E6})
E9 = icml["E9"]["aggregate"]
line(3, "TTT beats MAGIC on 16/17 at target 1e4, 3/17 at median test depth",
     {k: "%d/%d" % (E9[k]["ttt_better"], E9[k]["n"]) for k in ("platform|1e4|all", "platform|median_test_depth|all")})

# ---- step 4: reward ablation ----
P = e7["programs"]
for rew in ("R0", "R1", "R2"):
    rows = []
    for s in range(5):
        p = P["a_%s_s%d" % (rew, s)]
        fw, ns = p["frac_worse_than_magic"], p["n_settings"]
        rows.append("s%d raw %d/%d worse, u1 %d/%d, u2 %d/%d, truth %d/%d, r_dm %.3f" % (
            s, round(fw["raw"] * ns["raw"]), ns["raw"], round(fw["u1"] * ns["u1"]), ns["u1"],
            round(fw["u2"] * ns["u2"]), ns["u2"], round(fw["truth_mse"] * ns["truth_mse"]), ns["truth_mse"],
            p["r_entry_dm_median"]))
    line(4, "%s: R0 better than MAGIC on L_prim 21/23, worse U1/U2 23/23, truth 7/7; R2 beats MAGIC on truth 6/7 (mouse blood excluded, round 7); r_dm R0 0.86-0.87, R1/R2 -0.14 to -0.22" % rew,
         "\n             ".join(rows))
line(4, "all three preregistered predictions hold in 5 of 5 seeds", json.dumps(
    {k: (v.get("n_true") if "n_true" in v else {kk: vv["n_true"] for kk, vv in v.items()}) for k, v in e7["pred"]["a"].items()}))

# ---- step 5: beyond denoising ----
pr = bi["per_run"]
first = next(iter(pr.values())) if isinstance(pr, dict) else pr[0]
print("      (bi per_run type %s, n %d, keys of first: %s)" % (type(pr).__name__, len(pr), list(first)[:12] if isinstance(first, dict) else first))
line(5, "batch-free truth is not the top-scoring output in 35 of 36 runs; per configuration (truth_rank)",
     {k: v["truth_rank"] for k, v in bi["B1"].items()})
st = {k: v["station_sota"] for k, v in bi["B2"].items()}
hi = [k for k, v in st.items() if v["higher_overall"]]
line(5, "Station beats ComBat on overall in 9/12; in all 9 graph and embedding further from truth",
     "higher overall %d/12; of those lower U_graph %d, lower emb %d" % (
         len(hi), sum(st[k]["lower_U_graph"] for k in hi), sum(st[k]["emb"] < st[k]["combat_emb"] for k in hi)))

# ---- step 6: negative control ----
line(6, "SLDBench: truth best 6/6, tau = 1 every cell, 0 of 12 violations", json.dumps(sld["pred"]))
