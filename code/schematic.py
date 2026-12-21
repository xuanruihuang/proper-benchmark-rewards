"""Figure 1a-b: the MCV split, the rescaling Batson et al. prescribe, and the step the platform metric omits.

draw(ax_flow, ax_example, COL, INK, GREY) draws the flow diagram and a worked example for one gene.
The example's numbers are computed here (exact binomial sums), not typed in.
12-15 accessibility (reference/figures.md 3, 7): all text 9 pt at the final width, fewer words (the caption defines
the symbols), the two routes differ by line type (solid / dashed) as well as colour, no coloured text.
"""
import math
import numpy as np
from matplotlib.patches import FancyBboxPatch, Ellipse

FS = 9


def example_numbers(cp10k=1.0, n_test=1000):
    """One gene at `cp10k` counts per 10^4, test depth n_test. Returns test-entry support/probabilities,
    the platform optimum E[log1p(sX'')], and the unrescaled truth log1p(cp10k)."""
    p = cp10k / 1e4
    s = 1e4 / n_test
    k = np.arange(0, 12)
    pmf = np.array([math.comb(n_test, int(i)) * p ** i * (1 - p) ** (n_test - i) for i in k])
    vals = np.log1p(s * k)
    return dict(s=s, k=k, pmf=pmf, vals=vals, optimum=float((pmf * vals).sum()), truth=float(np.log1p(cp10k)),
                tail=float(1 - pmf.sum()))


def _box(ax, x, y, w, h, text, ec, ls="-", fc="white", lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=FS, color="#2f2f2f", zorder=3, linespacing=1.15)


def _arrow(ax, x0, y0, x1, y1, color, ls="-", lw=0.9):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=9,
                                shrinkA=0, shrinkB=0), zorder=1)


def draw(ax, ex, COL, INK, GREY):
    ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off")
    DASH = (0, (3, 2))

    # one cell's molecules: 10% go to the test split
    rng = np.random.default_rng(3)
    n = 40
    th = rng.uniform(0, 2 * np.pi, n); r = np.sqrt(rng.uniform(0, 1, n))
    cx, cy, rx, ry = 6.0, 25.0, 5.2, 9.5
    xs, ys = cx + rx * 0.82 * r * np.cos(th), cy + ry * 0.82 * r * np.sin(th)
    test = np.zeros(n, bool); test[rng.choice(n, 4, replace=False)] = True
    ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, fc="#f1eee8", ec=GREY, lw=0.7, zorder=0))
    ax.plot(xs[~test], ys[~test], "o", ms=2.6, mfc="white", mec=GREY, mew=0.7, zorder=1)
    ax.plot(xs[test], ys[test], "o", ms=2.8, mfc=INK, mec=INK, mew=0.7, zorder=1)
    ax.text(cx, cy + ry + 1.5, "one cell", ha="center", va="bottom", fontsize=FS, color=INK)

    # split into train (90%) and test (10%)
    _arrow(ax, cx + rx * 0.7, cy + ry * 0.7, 16.0, 42, GREY)
    _arrow(ax, cx + rx * 0.7, cy - ry * 0.7, 16.0, 8, GREY)
    _box(ax, 16.4, 42, 16.0, 8.0, "train 90%\ndenoise", INK)
    _arrow(ax, 33.4, 42, 35.4, 42, INK)
    _box(ax, 36.0, 42, 9.0, 7.0, "$\\hat{p}$", INK)
    _box(ax, 16.4, 8, 37.5, 7.5, "test 10%: log(1 + $sX''$)", INK)

    # two routes from the estimate to the score
    _arrow(ax, 46.0, 43.5, 50.0, 46.0, COL["u2"])
    _arrow(ax, 46.0, 40.5, 50.0, 30.0, COL["raw"], ls=DASH)
    _box(ax, 50.6, 46.0, 30.0, 8.0, "MCV: rescale\nto test depth", COL["u2"], lw=1.3)
    _box(ax, 50.6, 28.0, 30.0, 8.0, "platform:\nno rescaling", COL["raw"], ls=DASH, lw=1.3)

    # score
    _box(ax, 85.4, 28.0, 14.0, 9.0, "squared\nerror", INK)
    _arrow(ax, 81.6, 46.0, 91.5, 32.6, COL["u2"])
    _arrow(ax, 81.6, 28.0, 84.6, 28.0, COL["raw"], ls=DASH)
    _arrow(ax, 50.8, 8, 92.4, 8, INK)
    _arrow(ax, 92.4, 8, 92.4, 22.9, INK)

    # worked example: one gene at 1 CP10k, 1,000 test molecules
    e = example_numbers()
    keep = e["pmf"] > 1e-3
    for v, pr in zip(e["vals"][keep], e["pmf"][keep]):
        ex.plot([v, v], [0, pr], color=GREY, lw=2.2, solid_capstyle="butt")
    ex.text(e["vals"][1], e["pmf"][1] + 0.03, "1 molecule", fontsize=FS, color=INK, ha="center", va="bottom")
    ex.plot([e["optimum"]] * 2, [0, 1.0], color=COL["raw"], lw=1.3, ls=DASH)
    ex.plot([e["truth"]] * 2, [0, 0.62], color=INK, lw=1.3)
    ex.text(e["optimum"] + 0.08, 0.98, "metric optimum %.2f" % e["optimum"], fontsize=FS, color=INK, ha="left", va="top")
    ex.text(e["truth"] + 0.08, 0.60, "truth %.2f" % e["truth"], fontsize=FS, color=INK, ha="left", va="top")
    ex.set_xlim(-0.15, 3.4); ex.set_ylim(0, 1.08)
    ex.set_yticks([0, 0.5, 1.0])
    ex.set_xlabel("test entry, log(1 + $sX''$)")
    ex.set_ylabel("probability")
    return e
