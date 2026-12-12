"""Figure for the README: the vertex region and the v4 estimates.

    python make_figure_v4.py      # needs runs/v4/ground_truth.json, runs/v4/nn_pipeline.json,
                                  # runs/indicator/best_params.npz
"""
import json

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sftnn import indicator
from train import load_params

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
XI0 = np.exp(1j * np.pi / 3)


def images(z):
    """The six maps of the relabelling group that preserve the upper half-plane."""
    zc = np.conj(z)
    return [z, 1 / (1 - z), 1 - 1 / z, 1 - zc, 1 / zc, zc / (zc - 1)]


def main():
    gt = json.load(open("runs/v4/ground_truth.json"))
    nn = json.load(open("runs/v4/nn_pipeline.json"))
    arc = np.array([complex(x, y) for x, y in gt["boundary_points"]])
    arc = np.concatenate([[0.5 + 0j], arc[np.argsort(np.angle(arc - XI0))], [complex(*gt["M"])]])

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150, gridspec_kw={"width_ratios": [1.25, 1]})
    for a in (ax, bx):
        for s in a.spines.values():
            s.set_color(INK2); s.set_linewidth(0.6)
        a.tick_params(colors=INK2, labelsize=8)

    # (a) vertex region: exact boundary (six images of the computed arc) and the network's
    for k, img in enumerate(images(arc)):
        ax.plot(img.real, img.imag, color=BLUE, lw=2, label="exact boundary (traced graph)" if k == 0 else None)
    ind = load_params("runs/indicator/best_params.npz")
    X, Y = np.meshgrid(np.linspace(-1.3, 2.3, 721), np.linspace(0.002, 2.0, 400))
    Z = np.asarray(jax.jit(indicator.logit)(ind, jnp.asarray(X + 1j * Y)))
    cs = ax.contour(X, Y, Z, levels=[0], colors=ORANGE, linewidths=1.2, linestyles="--")
    ax.plot([], [], color=ORANGE, lw=1.2, ls="--", label="indicator network boundary (logit = 0)")
    # fundamental domain A cap V
    th = np.linspace(np.angle(complex(*gt["M"])), np.pi / 3, 50)
    A = np.concatenate([arc, np.exp(1j * th), [XI0, 0.5]])
    ax.fill(A.real, A.imag, color=AQUA, alpha=0.25, lw=0, label="fundamental domain $A\\cap V_{0,4}$ (1/12 of $V_{0,4}$)")
    for p, lab, off in ((0, "0", (0, -12)), (1, "1", (0, -12))):
        ax.plot([p], [0], marker="x", color=INK, ms=7, mew=1.5)
        ax.annotate(lab, (p, 0), textcoords="offset points", xytext=off, ha="center", color=INK, fontsize=9)
    pts = [(XI0, "$e^{i\\pi/3}$", (6, 4)), (complex(*gt["M"]), "$M=\\frac{23+10\\sqrt{2}\\,i}{27}$", (10, -16)),
           (0.5 + 5 * np.sqrt(2) / 4 * 1j, "$T=\\frac{1}{2}+\\frac{5\\sqrt{2}}{4}i$", (6, 4))]
    for z, lab, off in pts:
        ax.plot([z.real], [z.imag], "o", color=INK, ms=4)
        ax.annotate(lab, (z.real, z.imag), textcoords="offset points", xytext=off, color=INK, fontsize=8.5)
    for c in (-1, 0.5, 2):
        ax.annotate(f"cusp at {c:g}", (c, 0), textcoords="offset points", xytext=(0, -14), ha="center",
                    va="center", color=INK2, fontsize=8)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlim(-1.35, 2.35); ax.set_ylim(-0.25, 2.45); ax.set_aspect("equal")
    ax.set_xlabel("Re $\\xi$", color=INK, fontsize=9); ax.set_ylabel("Im $\\xi$", color=INK, fontsize=9)
    ax.set_title("(a) vertex region $V_{0,4}$, upper half ($\\xi\\to\\bar\\xi$ gives the rest)", color=INK,
                 fontsize=10, loc="left")
    ax.legend(loc="upper left", fontsize=7.5, frameon=False, labelcolor=INK)

    # (b) v4 estimates
    v4 = [r for r in gt["runs"] if r["levels"] == max(q["levels"] for q in gt["runs"])][0]["v4"]
    rows = [   # label, value, error bar, literature or this repo, printed value
        ("Belopolsky 1994", 72.39, None, "lit", "72.39"),
        ("Moeller 2004", 72.390, 0.003, "lit", "72.390"),
        ("Yang, Zwiebach 2005", 72.414, None, "lit", "72.414"),
        ("Erbin, Fırat: best network, trapezoid", 72.396, None, "lit", "72.396"),
        ("Erbin, Fırat: 4 networks, trapezoid", 72.320, 0.146, "lit", "72.320"),
        ("Erbin, Fırat: best network, Monte Carlo", 72.366, 0.096, "lit", "72.366"),
        ("this repo: networks, trapezoid", nn["trapezoid_nn"], None, "us", f"{nn['trapezoid_nn']:.3f}"),
        ("this repo: networks, Monte Carlo", nn["mc_nn_mean"], nn["mc_nn_std"], "us", f"{nn['mc_nn_mean']:.3f}"),
        ("this repo: exact $\\Theta$ and $a^*$, same grid", nn["trapezoid_exact"], None, "us",
         f"{nn['trapezoid_exact']:.3f}"),
        ("this repo: no networks, boundary-fitted", v4, None, "us", f"{v4:.4f}"),
    ]
    bx.axvline(v4, color=BLUE, lw=0.8, alpha=0.5)
    for i, (lab, val, err, kind, txt) in enumerate(rows[::-1]):
        col = INK2 if kind == "lit" else BLUE
        if err:
            bx.errorbar(val, i, xerr=err, fmt="o", color=col, ms=5, capsize=3, lw=1.2)
        else:
            bx.plot(val, i, "o", color=col, ms=5)
        bx.annotate(txt, (val, i), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7, color=INK)
    bx.set_yticks(range(len(rows))); bx.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8, color=INK)
    bx.set_xlabel("$v_4$", color=INK, fontsize=9)
    bx.grid(axis="x", color=GRID, lw=0.6); bx.set_axisbelow(True)
    bx.set_title("(b) four-tachyon contact term $v_4$", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig("figs/v4.png", facecolor="white")


if __name__ == "__main__":
    main()
