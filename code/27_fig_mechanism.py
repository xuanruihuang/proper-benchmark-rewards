"""ICML draft Fig. 2 (mechanism): panels a-c as in 07_figures.py Fig. 1; panel d now uses the downsampled ground
truth (E5, out/analysis/icml.json): per dataset and depth, primary metric of the true profile vs MAGIC v1.0.0.
Usage: 27_fig_mechanism.py   (writes out/figs_icml/fig_mechanism.pdf)
"""
import os, sys, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schematic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # same as opd.ROOT, without importing anndata
AN = "analysis.json"
A = os.path.join(ROOT, "out", "analysis")
OUT = os.path.join(ROOT, "out", "figs_icml"); os.makedirs(OUT, exist_ok=True)
res = json.load(open(os.path.join(A, AN)))
red = json.load(open(os.path.join(A, "rediscovery_summary.json")))["per_dataset"]
semi = json.load(open(os.path.join(A, "semisynth_summary.json")))["rows"]
desc = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "out", "describe", "*.json"))}
READS = {"allen_brain_atlas", "mouse_hspc_nestorowa2016", "mouse_blood_olsson_labelled"}
SHORT = {"allen_brain_atlas": "Allen brain", "mouse_hspc_nestorowa2016": "Mouse HSPC", "mouse_blood_olsson_labelled": "Mouse blood",
         "mouse_pancreas_atlas": "Mouse pancreas", "tabula_sapiens": "Tabula Sapiens", "tenx_1k_pbmc": "PBMC 1k",
         "immune_cells": "Immune cells", "zebrafish": "Zebrafish", "immune_cell_atlas": "Immune atlas",
         "tenx_5k_pbmc": "PBMC 5k", "dkd": "DKD", "pancreas": "Pancreas", "hcla": "HCLA", "tnbc_wu2021": "TNBC",
         "hypomap": "HypoMap", "cengen": "CeNGEN", "gtex_v9": "GTEx v9"}

# style: one meaning per colour, used the same way in every figure
INK, GREY, PALE = "#3a3a3a", "#9a9a9a", "#e6e6e6"
COL = {"raw": "#b5523b", "u1": "#3f6385", "u2": "#3f6385"}  # round 5: same colors as fig_truth (red primary metric, blue proper)          # platform metric / Poisson / rescaled log-MSE
LAB = {"raw": "Platform metric", "u1": "MCV Poisson", "u2": "Rescaled log-MSE"}
FS = 9   # 12-15 accessibility: drawn at the final width (6.75 in), all text >= 9 pt, no coloured text
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
                     "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS, "axes.linewidth": 0.7,
                     "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 3,
                     "ytick.major.size": 3, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 300})
MM = 1 / 25.4
FULL = 183 * MM

DS = sorted(desc, key=lambda d: desc[d]["s_test_median"])           # datasets ordered by s″ (shallow test at top)
UMI = [d for d in DS if d not in READS]


def letter(ax, s):
    ax.text(-0.02, 1.03, s, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=150)
    plt.close(fig)


def forest(axes, block, title_fmt, note):
    """Per-dataset Delta' under raw / U1 / U2 for one method vs MAGIC v1.0.0; filled = resolved, open = not."""
    y = np.arange(len(DS))[::-1]
    for ax, c in zip(axes, ("raw", "u1", "u2")):
        per, fl = block[c]["per_dataset"], block[c]["floors"]
        umi_vals = [per[d] for d in UMI if d in per]
        lim = max(abs(min(umi_vals)), abs(max(umi_vals))) * 1.35
        ax.axvspan(-lim * 2, 0, color="#f4f1ec", zorder=0)
        ax.axvline(0, color=INK, lw=0.6, zorder=1)
        for yi, d in zip(y, DS):
            if d not in per:
                continue
            v = per[d]; resolved = abs(fl[d]["diff"]) > fl[d]["floor"]
            mk = "o" if d not in READS else "D"
            if abs(v) > lim:  # off-scale (full-length datasets: tiny nd-perfect interval); arrow at the edge + value
                x = np.sign(v) * lim * 0.98
                ax.annotate("", xy=(x, yi), xytext=(x - np.sign(v) * lim * 0.16, yi),
                            arrowprops=dict(arrowstyle="-|>", color=COL[c], lw=0.8, mutation_scale=6))
                ax.text(x - np.sign(v) * lim * 0.19, yi, "%+.1f" % v, color=COL[c], fontsize=5.5,
                        ha="right" if v > 0 else "left", va="center")
                continue
            ax.plot(v, yi, mk, ms=3.6, mfc=COL[c] if resolved else "white", mec=COL[c], mew=0.8, zorder=3)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-0.8, len(DS) - 0.2)
        ax.set_title(LAB[c], color=COL[c], fontweight="bold")
        ax.set_xlabel(title_fmt)
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y); axes[0].set_yticklabels([SHORT[d] for d in DS])
    for ax in axes[1:]:
        ax.set_yticks([])
    axes[-1].text(1.0, -0.17, note, transform=axes[-1].transAxes, ha="right", va="top", fontsize=5.8, color=GREY)


# ---------- Fig 1: mechanism ----------
fig = plt.figure(figsize=(6.75, 4.7))
top = fig.add_gridspec(1, 2, width_ratios=[2.35, 1], wspace=0.28, left=0.02, right=1.0, top=1.0, bottom=0.605)
bot = fig.add_gridspec(1, 2, width_ratios=[1, 1.2], wspace=0.62, left=0.115, right=1.0, top=0.45, bottom=0.0)
fa, fb = fig.add_subplot(top[0]), fig.add_subplot(top[1])
schematic.draw(fa, fb, COL, INK, GREY)
fa.text(0.0, 1.0, "a", transform=fa.transAxes, fontweight="bold", fontsize=10, ha="left", va="top")
letter(fb, "b")
a, b = fig.add_subplot(bot[0]), fig.add_subplot(bot[1])
s = np.logspace(-1.7, 2.4, 300)
a.plot(s, np.log1p(s) / s, color=INK, lw=1.0)
for d in DS:
    sd = desc[d]["s_test_median"]; f = np.log1p(sd) / sd
    if d in READS:
        a.plot(sd, f, "D", ms=5, mfc="white", mec=COL["raw"], mew=0.9, zorder=3)
    else:
        a.plot(sd, f, "o", ms=4.6, mfc=COL["raw"], mec=COL["raw"], mew=0.9, zorder=3)
lo, hi = min(desc[d]["s_test_median"] for d in UMI), max(desc[d]["s_test_median"] for d in UMI)
a.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.6, mfc=COL["raw"], mec=COL["raw"], label="UMI"),
                  Line2D([], [], ls="", marker="D", ms=5, mfc="white", mec=COL["raw"], label="read count")],
         loc="lower left", frameon=False, handletextpad=0.2, borderaxespad=0.1)
a.set_xscale("log"); a.set_ylim(0, 1.05)
a.set_xlabel("$s$ = 10$^4$ / median test depth")
a.set_ylabel("metric optimum / truth\n(low-expression entries)")
letter(a, "c")
E5 = json.load(open(os.path.join(A, "icml.json")))["E5"]["per"]
# 12-17 (second review, both builders): the paper's result in one panel - median gain over MAGIC v1.0.0 on the primary
# metric and against the truth over the 21 dataset-depth pairs (was: primary metric of the truth vs MAGIC v1.0.0).
ROWS = [("ttt", "TTT-Discover"), ("evoduet", "EvoDuet"), ("aster", "Aster"), ("tusoai", "TusoAI"), ("simpletes", "SimpleTES"), None,
        ("magic_dm_sink", "depth map"), None, ("magic_v11", "MAGIC v1.1"), ("dca", "DCA"), ("cellmapper", "CellMapper"), None, ("truth", "the truth")]
def gain(m, q):
    v = [100 * (1 - R["methods"][m][q]["value"] / R["methods"]["magic"][q]["value"]) for R in E5.values()]
    assert len(v) == 21, (m, len(v))
    return float(np.median(v))
yy, ticks, labs = 0.0, [], []
b.axvline(0, color=INK, lw=0.7, zorder=1)
for row in ROWS:
    if row is None:
        yy -= 0.45; continue
    g, h = gain(row[0], "raw"), gain(row[0], "truth_mse")
    print(row[1], round(g, 1), round(h, 1))
    b.plot([g, h], [yy, yy], color="#c9c9c9", lw=1.3, zorder=2, solid_capstyle="butt")
    b.plot(g, yy, "o", ms=5.2, mfc=COL["raw"], mec=COL["raw"], zorder=3)
    b.plot(h, yy, "*", ms=8.5, mfc=INK, mec=INK, mew=0, zorder=4)
    ticks.append(yy); labs.append(row[1]); yy -= 1
b.set_yticks(ticks); b.set_yticklabels(labs); b.tick_params(axis="y", length=0)
b.set_ylim(yy + 0.4, 0.6); b.set_xlim(-145, 108)
b.spines["left"].set_visible(False)
b.set_xlabel("gain over MAGIC v1.0.0 (%)")
b.legend(handles=[Line2D([], [], ls="", marker="o", ms=5.2, mfc=COL["raw"], mec=COL["raw"], label="primary metric"),
                  Line2D([], [], ls="", marker="*", ms=8.5, mfc=INK, mec=INK, label="error against the truth")],
         loc="lower center", bbox_to_anchor=(0.42, 0.99), ncol=2, frameon=False, handletextpad=0.1, columnspacing=1.0, borderaxespad=0.0)
b.text(-0.36, 1.03, "d", transform=b.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
save(fig, "fig_mechanism")
