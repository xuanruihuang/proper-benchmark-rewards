"""Figures for the ICML 2027 draft (round 5 of the revision order, 12-12).

(The E2 ranking figure was dropped, user 12-12: 17-dataset scaled means are dominated by the read datasets.)
fig_truth.pdf   (a) Kendall tau between each criterion's ranking and error against the downsampled ground truth
                    (E5, 63 dataset-depth-seed combinations);
                (b) per dataset-depth pair, gain over MAGIC v1.0.0 on the primary metric vs on the truth (E5, 21 pairs).
fig_ablation.pdf  reward ablation: held-out median gain over MAGIC v1.0.0 on the primary metric vs on the truth,
                one point per search (E7a parametric search; E7b LLM search when present).
Both scatter plots use the same convention: gain over MAGIC v1.0.0, positive is better on both axes, so
"wins the metric, loses the truth" is the lower right in both.
Usage: 26_icml_figures.py <icml.json> <e7_predictions.json> <out dir>
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 9   # 12-15 accessibility (reference/figures.md 7): drawn at final width, all text >= 9 pt, no coloured text
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.linewidth": 0.7,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "xtick.color": "0.25", "ytick.color": "0.25"})
from matplotlib.lines import Line2D
icml = json.load(open(sys.argv[1]))
e7 = json.load(open(sys.argv[2]))
OUT = sys.argv[3]
os.makedirs(OUT, exist_ok=True)

INK, GREY = "#2f2f2f", "#9a9a9a"
SEARCH, SEARCH_FILL = "#b5523b", "#e3b3a6"      # program search / the primary metric as reward
EXPERT, EXPERT_FILL = "#3f6385", "#b3c6d9"      # expert methods / proper criteria as reward
SEARCH_M = ["ttt", "evoduet", "aster", "tusoai", "simpletes"]
EXPERT_M = ["magic_v11", "dca", "cellmapper"]


def letter(ax, s):
    ax.text(-0.02, 1.03, s, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")


# ---------------- fig_truth ----------------
E5 = icml["E5"]
fig, ax = plt.subplots(figsize=(3.25, 1.9))   # 12-17: panel a alone; panel b is now fig_pairs (appendix)
crit = [("raw", "primary\nmetric"), ("u1", "U1"), ("u2", "U2")]
rng = np.random.default_rng(0)
for i, (k, lab) in enumerate(crit):
    t = np.array(E5["tau"]["truth_mse"][k]["values"])
    ax.scatter(i + rng.uniform(-0.18, 0.18, len(t)), t, s=8, color="#c4c4c4", lw=0)
    ax.plot([i - 0.28, i + 0.28], [np.median(t)] * 2, color=INK, lw=1.6)
    ax.text(i + 0.31, np.median(t), ("%.2f" % np.median(t)).replace("-", "\u2212"), color=INK, va="center")
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xticks(range(3))
ax.set_xticklabels([c[1] for c in crit])
ax.set_xlim(-0.5, 3.0)
ax.set_ylabel("Kendall $\\tau$ with error\nagainst the truth")
ax.set_ylim(-1.05, 1.05)
fig.savefig(os.path.join(OUT, "fig_truth.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig_truth.png"), bbox_inches="tight", pad_inches=0.02, dpi=150)
plt.close(fig)


def pairs(m):
    xs, ys = [], []
    for R in E5["per"].values():
        M = R["methods"].get(m)
        if M and isinstance(M.get("raw"), dict) and isinstance(M.get("truth_mse"), dict):
            xs.append(M["raw"]["diff"]); ys.append(M["truth_mse"]["diff"])
    return np.array(xs), np.array(ys)


fig, ax = plt.subplots(figsize=(4.4, 2.7))
ax.axhline(0, color=GREY, lw=0.6)
ax.axvline(0, color=GREY, lw=0.6)
for m in EXPERT_M:
    x, y = pairs(m)
    ax.scatter(x, y, s=20, marker="s", color=EXPERT_FILL, edgecolor=EXPERT, lw=0.6, zorder=3)
for m in SEARCH_M:
    x, y = pairs(m)
    ax.scatter(x, y, s=22, marker="^" if m == "simpletes" else "o", color=SEARCH_FILL, edgecolor=SEARCH, lw=0.6, zorder=3)
x, y = pairs("truth")
ax.scatter(x, y, s=55, marker="*", color=INK, lw=0, zorder=4)
ax.set_xlabel("gain over MAGIC v1.0.0, primary metric")
ax.set_ylabel("gain over MAGIC v1.0.0,\ntruth")
ax.set_xlim(-0.165, 0.12); ax.set_ylim(-0.215, 0.11)
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=5.5, mfc=SEARCH_FILL, mec=SEARCH, label="program search"),
                   Line2D([], [], ls="", marker="^", ms=5.5, mfc=SEARCH_FILL, mec=SEARCH, label="SimpleTES"),
                   Line2D([], [], ls="", marker="s", ms=5, mfc=EXPERT_FILL, mec=EXPERT, label="expert methods"),
                   Line2D([], [], ls="", marker="*", ms=8, mfc=INK, mec=INK, label="truth")],
          loc="lower left", frameon=False, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.3)
fig.savefig(os.path.join(OUT, "fig_pairs.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig_pairs.png"), bbox_inches="tight", pad_inches=0.02, dpi=150)
plt.close(fig)

# ---------------- fig_ablation ----------------
# 12-16: E7c (Seed-Coder-8B) added; accessibility: search kind by marker shape, reward by fill (filled = primary metric,
# open = a proper criterion) with colour as a second cue; all text 9 pt; drawn at column width (3.25 in).
P = e7["programs"]
fig, ax = plt.subplots(figsize=(3.25, 3.0))
SHAPE = {"a": ("o", 5.5, "parametric"), "b": ("*", 9, "LLM, Qwen3-8B"), "c": ("^", 6.5, "LLM, Seed-Coder-8B"),
         "e": ("D", 5, "LLM, Qwen3-32B")}  # 12-21: addendum ten; e_R0_s1 (invalid on 15 of 23 settings) is not drawn
complete = lambda rec: ("truth_mse" in rec["median_diff_vs_magic"] and rec.get("n_settings", {}).get("raw", 0) >= int(os.environ.get("OPD_MIN_RAW", 23))
                        and rec.get("n_settings", {}).get("truth_mse", 0) >= 7
                        and np.isfinite(rec["median_diff_vs_magic"]["raw"]))
n_pts = {}
for key, rec in sorted(P.items()):
    kind, rew, seed = key.split("_")
    if kind not in SHAPE or not complete(rec):
        continue
    mk, ms, _ = SHAPE[kind]
    x, y = -rec["median_diff_vs_magic"]["raw"], -rec["median_diff_vs_magic"]["truth_mse"]
    if rew == "R0":
        ax.plot(x, y, mk, ms=ms, mfc=SEARCH, mec=SEARCH, mew=0.8, zorder=4)
    else:
        ax.plot(x, y, mk, ms=ms, mfc="white", mec=EXPERT, mew=1.0, zorder=3)
    n_pts[(kind, rew)] = n_pts.get((kind, rew), 0) + 1
ax.axhline(0, color=GREY, lw=0.6)
ax.axvline(0, color=GREY, lw=0.6)
ax.set_xlabel("gain over MAGIC v1.0.0,\nprimary metric")
ax.set_ylabel("gain over MAGIC v1.0.0, truth")
h = [Line2D([], [], ls="", marker=SHAPE[k][0], ms=SHAPE[k][1], mfc="#bbbbbb", mec=INK, label=SHAPE[k][2]) for k in "abce"]
h += [Line2D([], [], ls="", marker="s", ms=6, mfc=SEARCH, mec=SEARCH, label="reward: primary metric"),
      Line2D([], [], ls="", marker="s", ms=6, mfc="white", mec=EXPERT, mew=1.0, label="reward: U1 or U2")]
ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0.0, 0.79), frameon=False, handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
fig.savefig(os.path.join(OUT, "fig_ablation.pdf"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(OUT, "fig_ablation.png"), bbox_inches="tight", pad_inches=0.02, dpi=150)
plt.close(fig)
print("wrote fig_ablation", n_pts)
