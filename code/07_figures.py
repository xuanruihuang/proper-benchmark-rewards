"""Main-text figures from the analysis outputs (no recomputation of any criterion).

Usage: 07_figures.py [analysis.json]   (default analysis.json; analysis_interim.json for the interim draft)
Reads out/analysis/{<analysis>, rediscovery_summary.json, semisynth_summary.json}, out/describe/*.json.
Writes out/figures/fig{1..6}.pdf and .png.

One sentence per figure:
  1  Without the prescribed rescaling the metric's optimum is compressed by ln(1+s'')/s'', so on simulated data the
     true expression loses to MAGIC v1.0.0 (a, b: schematic and one-gene example from schematic.py).
  2  The metric and both unbiased criteria rank the two MAGIC versions in opposite order.
  3  On every UMI dataset a zero-parameter depth map recovers TTT's gain, and TTT has already applied it.
  4  TTT's gain over MAGIC v1.0.0 reverses under both unbiased criteria on every UMI dataset.
  5  As the held-out test deepens, the metric's preference for TTT shrinks and flips; the unbiased criteria do not move.
  6  The size of the disagreement is predicted, before scoring, by how much the metric compresses.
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
AN = sys.argv[1] if len(sys.argv) > 1 else "analysis.json"
A = os.path.join(ROOT, "out", "analysis")
OUT = os.path.join(ROOT, "out", "figures"); os.makedirs(OUT, exist_ok=True)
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
COL = {"raw": "#9b4a3c", "u1": "#2f5d7c", "u2": "#4e7d68"}           # platform metric / Poisson / rescaled log-MSE
LAB = {"raw": "Platform metric", "u1": "MCV Poisson", "u2": "Rescaled log-MSE"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "savefig.dpi": 300})
MM = 1 / 25.4
FULL = 183 * MM

DS = sorted(desc, key=lambda d: desc[d]["s_test_median"])           # datasets ordered by s″ (shallow test at top)
UMI = [d for d in DS if d not in READS]


def letter(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontweight="bold", fontsize=8, ha="right", va="bottom")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=200)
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
fig = plt.figure(figsize=(FULL, 112 * MM))
top = fig.add_gridspec(1, 2, width_ratios=[2.9, 1], wspace=0.2, left=0.0, right=1.0, top=1.0, bottom=0.58)
bot = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.35, left=0.0, right=1.0, top=0.47, bottom=0.0)
fa, fb = fig.add_subplot(top[0]), fig.add_subplot(top[1])
schematic.draw(fa, fb, COL, INK, GREY)
fa.text(0.0, 1.0, "a", transform=fa.transAxes, fontweight="bold", fontsize=8, ha="left", va="top")
letter(fb, "b")
a, b = fig.add_subplot(bot[0]), fig.add_subplot(bot[1])
s = np.logspace(-1.7, 2.4, 300)
a.plot(s, np.log1p(s) / s, color=INK, lw=1.0)
for d in DS:
    sd = desc[d]["s_test_median"]; f = np.log1p(sd) / sd
    a.plot(sd, f, "o" if d not in READS else "D", ms=3.4, mfc=COL["raw"] if d not in READS else "white",
           mec=COL["raw"], mew=0.8, zorder=3)
lo, hi = min(desc[d]["s_test_median"] for d in UMI), max(desc[d]["s_test_median"] for d in UMI)
a.axvspan(lo, hi, color="#f4f1ec", zorder=0)
a.text(np.sqrt(lo * hi), 0.92, "14 UMI datasets\nfactor %.2f–%.2f" % (np.log1p(hi) / hi, np.log1p(lo) / lo),
       ha="center", va="top", fontsize=6, color=INK)
a.text(0.06, 0.80, "full-length", ha="left", fontsize=6, color=GREY)
a.text(4.6, 0.43, "Mouse blood", ha="left", fontsize=6, color=GREY)
a.set_xscale("log"); a.set_ylim(0, 1.05)
a.set_xlabel("$s''$ = 10$^4$ / test depth (median per dataset)")
a.set_ylabel("metric optimum / true expression\n(low-expression entries, $\\ln(1+s'')/s''$)")
letter(a, "c")
for kind, mk in (("knn", "o"), ("gamma", "s")):
    R = [r for r in semi if r["kind"] == kind and r["umi"]]
    b.plot([r["magic_raw"] for r in R], [r["truth_raw"] for r in R], mk, ms=3.4, mfc="white" if kind == "gamma" else INK,
           mec=INK, mew=0.7, label={"knn": "15-NN truth", "gamma": "cluster × Gamma truth"}[kind])
mx = max(max(r["truth_raw"], r["magic_raw"]) for r in semi if r["umi"]) * 1.05
b.plot([0, mx], [0, mx], color=GREY, lw=0.6, ls="--")
b.set_xlim(0, mx); b.set_ylim(0, mx); b.set_aspect("equal")
b.text(0.05 * mx, 0.93 * mx, "true expression scores worse", fontsize=6, color=INK, va="top")
b.set_xlabel("platform metric, MAGIC v1.0.0"); b.set_ylabel("platform metric, true expression")
b.legend(frameon=False, loc="lower right", handletextpad=0.2)
letter(b, "d")
save(fig, "fig1")

# ---------- Fig 2: two MAGIC versions ----------
fig, axes = plt.subplots(1, 3, figsize=(FULL, 70 * MM), gridspec_kw=dict(wspace=0.12))
forest(axes, res["verdicts_all"]["magic_v11"], "Δ′, MAGIC v1.1 vs v1.0.0", "right of 0: MAGIC v1.1 better; "
       "filled: beyond the detection floor; ◆ read-count datasets; rows ordered by median $s''$")
save(fig, "fig2")

# ---------- Fig 3: three tests ----------
fig, axes = plt.subplots(1, 3, figsize=(FULL, 70 * MM), gridspec_kw=dict(wspace=0.12))
y = np.arange(len(DS))[::-1]
spec = [("r_entry", "entrywise correlation r", 0.7, (-0.1, 1.0)),
        ("frac", "share of TTT's gain recovered", 0.5, (-0.8, 1.4)),
        ("stack", "change in platform metric when mapped again", 0.0, (-0.004, 0.016))]
for ax, (k, xl, thr, lim) in zip(axes, spec):
    ax.axvspan(lim[0], thr, color="#f4f1ec", zorder=0)
    ax.axvline(thr, color=INK, lw=0.6)
    for yi, d in zip(y, DS):
        v = red[d][k]; ok = red[d]["pass"]
        seeds = red[d]["per_seed"][k]
        ax.plot([min(seeds), max(seeds)], [yi, yi], color=INK, lw=0.6)
        ax.plot(v, yi, "o" if d not in READS else "D", ms=3.6, mfc=INK if ok else "white", mec=INK, mew=0.8, zorder=3)
    ax.set_xlim(*lim); ax.set_ylim(-0.8, len(DS) - 0.2)
    ax.set_xlabel(xl)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
axes[0].set_yticks(y); axes[0].set_yticklabels([SHORT[d] for d in DS])
for ax in axes[1:]:
    ax.set_yticks([])
axes[0].set_title("TTT's change vs\nthe depth map's (pass ≥ 0.7)", fontsize=6.5)
axes[1].set_title("depth map alone: share\nof TTT's gain (pass ≥ 0.5)", fontsize=6.5)
axes[2].set_title("map applied to TTT's output\n(pass > 0: already compressed)", fontsize=6.5)
axes[2].text(1.0, -0.17, "filled: all three tests pass (mean of seeds 0–2); bar: range over seeds (mostly within the symbol); ◆ read-count datasets",
             transform=axes[2].transAxes, ha="right", va="top", fontsize=5.8, color=GREY)
save(fig, "fig3")

# ---------- Fig 4: TTT under the unbiased criteria ----------
fig, axes = plt.subplots(1, 3, figsize=(FULL, 70 * MM), gridspec_kw=dict(wspace=0.12))
forest(axes, res["verdicts_all"]["ttt"], "Δ′, TTT vs MAGIC v1.0.0", "right of 0: TTT better; "
       "filled: beyond the detection floor; ◆ read-count datasets; rows ordered by median $s''$")
save(fig, "fig4")

# ---------- Fig 5: depth curve ----------
QS = [("q0.025", 0.025), ("q0.050", 0.05), ("q0.100", 0.1), ("q0.250", 0.25), ("full", 0.5)]
cur = res["depth_curve"]
fig, axes = plt.subplots(1, 3, figsize=(FULL, 52 * MM), sharey=True, gridspec_kw=dict(wspace=0.1))
for ax, c in zip(axes, ("raw", "u1", "u2")):
    M = np.array([[cur[d][l][c] for l, _ in QS] for d in cur])
    q = [v for _, v in QS]
    ax.axhline(0, color=INK, lw=0.6)
    for row in M:
        ax.plot(q, row, color=COL[c], lw=0.5, alpha=0.35)
    ax.plot(q, np.median(M, 0), color=COL[c], lw=1.6, marker="o", ms=3)
    ax.axvline(0.05, color=GREY, lw=0.5, ls=":")
    ax.set_xscale("log"); ax.set_xticks(q); ax.set_xticklabels(["2.5", "5", "10", "25", "50"])
    ax.set_title(LAB[c], color=COL[c], fontweight="bold")
axes[1].set_xlabel("held-out test depth, % of the original molecules")
axes[0].set_ylabel("Δ′, TTT vs MAGIC v1.0.0\n(> 0: TTT better)")
axes[0].text(0.053, axes[0].get_ylim()[0] * 0.97, "test:train depth\n≈ platform's", fontsize=5.8, color=GREY, va="bottom")
axes[2].text(1.0, -0.22, "14 UMI datasets, training fraction 0.5; thin: datasets; thick: median", transform=axes[2].transAxes,
             ha="right", va="top", fontsize=5.8, color=GREY)
save(fig, "fig5")

# ---------- Fig 6: prediction ----------
F = res["prediction_one"]["u2"]["F"]; rho, p = res["prediction_one"]["u2"]["spearman_J"]
fig, ax = plt.subplots(figsize=(89 * MM, 70 * MM))
RIGHT = ("cengen", "gtex_v9", "allen_brain_atlas", "mouse_hspc_nestorowa2016")
LEFT = ("mouse_blood_olsson_labelled", "zebrafish")
LEAD = sorted(("dkd", "hypomap", "tnbc_wu2021", "hcla"), key=lambda d: -F[d])   # labelled through leader lines
for d in DS:
    x, yv = desc[d]["J_over_mse_nd"], F[d]
    ax.plot(x, yv, "o" if d not in READS else "D", ms=3.8, mfc=INK if d not in READS else "white", mec=INK, mew=0.8)
    if d in RIGHT:
        ax.text(x + 0.015, yv, SHORT[d], fontsize=5.5, va="center", color=INK)
    elif d in LEFT:
        ax.text(x - 0.015, yv, SHORT[d], fontsize=5.5, va="center", ha="right", color=INK)
for i, d in enumerate(LEAD):
    ax.annotate(SHORT[d], xy=(desc[d]["J_over_mse_nd"], F[d]), xytext=(0.43, 0.25 - 0.045 * i), fontsize=5.5,
                color=INK, va="center", arrowprops=dict(arrowstyle="-", color=GREY, lw=0.4, shrinkA=1, shrinkB=2))
ax.axhline(0, color=GREY, lw=0.5)
ax.set_xlabel("predicted excess error of the correct answer,\nrelative to no denoising (computed before any method was run)")
ax.set_ylabel("disagreement\n(TTT's Δ′, platform metric − rescaled log-MSE)")
ax.text(0.03, 0.97, "Spearman ρ = %.2f, one-sided p %s" % (rho, "< 10$^{-4}$" if p == 0 else "= %.4f" % p),
        transform=ax.transAxes, va="top", fontsize=6.5)
save(fig, "fig6")
print("written", OUT)
