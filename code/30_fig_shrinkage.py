"""ICML draft figure for Sec. 4 ("The published gains are the shrinkage").
(a) per system and dataset: entrywise correlation between the program's change to MAGIC v1.0.0 and the depth map's
    change (x) vs the fraction of the program's primary-metric gain that the depth map recovers (y); mean of seeds 0-2,
    the same files and seeds as E3 in 21_icml_analysis.py; shaded: diagnostics (i) and (ii) pass.
(b) TTT-Discover's relative gain over MAGIC v1.0.0 on the primary metric per dataset, with the platform's
    normalization target 1e4 and with each dataset's median test depth (out/sensitivity, as E9).
12-15 accessibility (reference/figures.md 3, 7): drawn at the final width (6.75 in), all text >= 9 pt, no colour-only
distinction (read-count lines are dashed with square markers), no coloured text.
Usage: 30_fig_shrinkage.py   (run from the project root on the server; writes out/figs_icml/fig_shrinkage.pdf)
"""
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

A = "out/analysis"
OUT = "out/figs_icml"; os.makedirs(OUT, exist_ok=True)
icml = json.load(open(os.path.join(A, "icml.json")))
DS = sorted(icml["E3"]["ttt"]["passed"])
READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}

FS = 9
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.linewidth": 0.7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "xtick.color": "0.25", "ytick.color": "0.25"})
INK, GREY = "#2f2f2f", "#8a8a8a"
SEARCH = "#b5523b"            # programs found by program search (same as fig_truth / fig_ablation)
SEARCH_FILL = "#e3b3a6"

# ---- data (a)
t = {}
for f in glob.glob("out/rediscovery/*.json"):
    j = json.load(open(f))
    if j["dataset"] in DS and j["seed"] in (0, 1, 2):
        t.setdefault(j["method"], {}).setdefault(j["dataset"], {})[j["seed"]] = (j["r_entry"], j["frac"])
pts = {}
for m, dd in t.items():
    pts[m] = {d: np.mean(list(v.values()), 0) for d, v in dd.items() if len(v) == 3}
# ---- data (b)
gain = {}
for d in DS:
    j = json.load(open("out/sensitivity/%s.json" % d))
    S = j["scores"]
    gain[d] = {k: 100 * (S["magic"][k] - S["ttt"][k]) / S["magic"][k]
               for k in ("platform|1e4|all", "platform|median_test_depth|all")}

fig, (a, b) = plt.subplots(1, 2, figsize=(6.75, 2.6), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})

# (a)
YLO, YHI = -0.6, 1.6
a.add_patch(Rectangle((0.7, 0.5), 0.32, YHI + 0.05 - 0.5, color="#f1eee8", zorder=0, lw=0))
a.axhline(0, color=GREY, lw=0.6)
for m in ("ttt", "evoduet", "aster", "simpletes", "pr39"):
    xy = np.array(list(pts[m].values()))
    y = np.clip(xy[:, 1], YLO, YHI)
    if m == "pr39":
        a.scatter(xy[:, 0], y, s=26, marker="X", color="#c8c8c8", edgecolor=INK, lw=0.5, zorder=3)
    else:
        a.scatter(xy[:, 0], y, s=20, marker="o", color=SEARCH_FILL, edgecolor=SEARCH, lw=0.6, zorder=3, alpha=0.9)
a.set_xlim(-0.2, 1.02); a.set_ylim(YLO - 0.08, YHI + 0.08)
a.set_xlabel("correlation with the depth map's change")
a.set_ylabel("share of the gain\nthe depth map recovers")
a.text(0.86, 0.55, "(i), (ii)\npass", color=INK, va="bottom", ha="center")
a.legend(handles=[Line2D([], [], ls="", marker="o", ms=5.5, mfc=SEARCH_FILL, mec=SEARCH, label="program search"),
                  Line2D([], [], ls="", marker="X", ms=6.5, mfc="#c8c8c8", mec=INK, label="PR #39")],
         loc="upper left", bbox_to_anchor=(0.0, 0.66), frameon=False, handletextpad=0.2, borderaxespad=0.1)
a.text(-0.02, 1.03, "a", transform=a.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")

# (b) slope chart: UMI solid with circles, read count dashed with squares
for d in DS:
    g0, g1 = gain[d]["platform|1e4|all"], gain[d]["platform|median_test_depth|all"]
    if d in READS:
        b.plot([0, 1], [g0, g1], color=GREY, lw=0.8, ls=(0, (3, 2)), marker="s", ms=4, mfc="white", mec=GREY)
    else:
        b.plot([0, 1], [g0, g1], color=SEARCH, lw=0.8, alpha=0.85, marker="o", ms=4, mfc=SEARCH, mec=SEARCH)
b.axhline(0, color=INK, lw=0.6)
b.set_xticks([0, 1]); b.set_xticklabels(["platform\n($10^4$)", "median\ntest depth"])
b.set_xlim(-0.25, 1.25)
b.set_ylabel("TTT-Discover's gain over\nMAGIC v1.0.0 (%)")
b.set_xlabel("normalization target")
b.legend(handles=[Line2D([], [], color=SEARCH, lw=0.8, marker="o", ms=4, label="UMI (14)"),
                  Line2D([], [], color=GREY, lw=0.8, ls=(0, (3, 2)), marker="s", ms=4, mfc="white", label="read count (3)")],
         loc="lower left", frameon=False, handlelength=1.8, borderaxespad=0.1)
b.text(-0.02, 1.03, "b", transform=b.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")

fig.savefig(os.path.join(OUT, "fig_shrinkage.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig_shrinkage.png"), bbox_inches="tight", pad_inches=0.02, dpi=150)
n_pos = {k: sum(gain[d][k] > 0 for d in DS) for k in ("platform|1e4|all", "platform|median_test_depth|all")}
print("datasets", len(DS), "methods", {m: len(v) for m, v in pts.items()}, "positive gain", n_pos)
print("size (in):", fig.get_size_inches())
