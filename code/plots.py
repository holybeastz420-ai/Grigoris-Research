"""Static plots generated solely from the accompanying result tables."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from core import read_rows
from verify import numbers

BLUE = "#195e98"
RED = "#b44322"
GREEN = "#087560"
INK = "#192938"
MUTED = "#485865"

mpl.rcParams.update({
    "axes.edgecolor": "#bbc7cc", "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titleweight": 600,
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10.,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "legend.frameon": False, "font.size": 9.5, "font.family": "DejaVu Sans",
    "lines.linewidth": 2., "legend.fontsize": 8.7, "grid.color": "#e2e8e9",
    "axes.axisbelow": True,
})


def save(fig, path):
    fig.savefig(path, dpi=175, facecolor="white", bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def kernel_figure(out):
    designs = read_rows(out/"designs.csv")
    c = read_rows(out/"circle.csv")
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(12.4, 3.65),
                                    gridspec_kw={"width_ratios": [1.3, 1., 1.]},
                                    layout="constrained")
    labels = ["1 sign per line", "1 sign missing", "All 15 pairs", "All 25 pairs"]
    kinds = ["single", "one_missing", "minimal", "balanced"]
    i = np.arange(4)
    for m, color, offset, label in (("I", RED, -.16, "Independent"), ("S", BLUE, .16, "Shared")):
        y = [next(float(row["raw"]) for row in designs if row["target"] == "mixed"
                  and row["design"] == kind and row["d"] == "5"
                  and row["model"] == m) for kind in kinds]
        ax.barh(i+offset, y, height=.29, color=color, label=label)
        for k, value in enumerate(y):
            ax.text(value+.012, k+offset, f"{value:.3f}" if value > 1e-12 else r"$<10^{-12}$",
                    va="center", fontsize=8.3, color=color)
    ax.set(yticks=i, yticklabels=labels, xlim=(0, .81), ylim=(4.25, -.5),
           xlabel="Test RMSE", title="A   Identifying inputs, d = 5")
    ax.legend(loc="lower left", ncol=2, columnspacing=1., borderpad=0., handlelength=1.)
    ax.grid(axis="x")
    reg = [r for r in c if r["model"] == "I" and r["target"] == "mixed"]
    n = numbers(reg, "n")
    limit = float(reg[-1]["constant"])
    bx.loglog(n, numbers(reg, "rmse"), "o-", color=RED, ms=4., label="Interpolant")
    small = [r for r in reg if r["measured_best"]]
    bx.loglog(numbers(small, "n"), numbers(small, "measured_best"), "s", ms=3.8,
              color=GREEN, label="Best span fit")
    bx.loglog(n, limit/n**2, "--", color=MUTED, lw=1.25, label=r"$2.0794/n^2$")
    bx.grid()
    bx.set(title="B   Independent on a circle", xlabel="Signed centers, n", ylabel="Integrated RMSE")
    bx.legend()
    for key, label, color in [("mixed", "Mixed", RED), ("cosine", "Cosine", BLUE),
                              ("constant", "Constant", GREEN)]:
        group = [r for r in c if r["target"] == key and r["model"] == "I" and int(r["n"]) >= 8]
        cx.axhline(float(group[-1]["constant"]), ls="--", color=color, alpha=.65, lw=1.2)
        cx.plot(numbers(group, "n"), numbers(group, "n2_rmse"), "o-", color=color, label=label, ms=3)
    cx.set_xscale("log", base=2)
    cx.set_xticks([8, 16, 32, 64, 128, 256, 512], [8, 16, 32, 64, 128, 256, 512])
    cx.set(title="C   Predicted limits (dashed)", ylabel=r"$n^2$ × RMSE",
           xlabel="Signed centers, n", ylim=(.85, 3.))
    cx.legend(loc="upper right", borderaxespad=.2)
    cx.grid(axis="x")
    save(fig, out/"kernels.png")


def training_figures(out):
    """Mean raw error with matched settings, then one complete angular slice."""
    summary = read_rows(out/"fit_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.9, 3.7))
    for ax, d in zip(axes, (2, 3, 5)):
        for model, label, col in (("I", "Independent", RED), ("S", "Shared", BLUE)):
            for start, ls, mk in (("ordinary", "-", "o"), ("centered", "--", "s")):
                group = [r for r in summary if r["condition"] == "main"
                         and r["start"] == start and int(r["d"]) == d and r["model"] == model]
                x = numbers(group, "width")
                y = numbers(group, "raw")
                ax.fill_between(x, numbers(group, "raw_lo"), numbers(group, "raw_hi"),
                                color=col, alpha=.09, linewidth=0)
                ax.plot(x, y, ls=ls, marker=mk, ms=4.5, label=label+", "+start, color=col,
                        markerfacecolor=col if start == "ordinary" else "white")
        ax.set_xscale("log", base=4)
        ax.set_xticks(x, [f"{int(j):,}" for j in x])
        ax.grid(axis="y")
        ax.set(title=f"d = {d}    ·    {2*d*d} training inputs", xlabel="Width",
               ylim=(0, {2:.2, 3:.36, 5:.43}[d]))
    axes[0].set_ylabel("Single-pass test RMSE")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4)
    fig.subplots_adjust(wspace=.26, left=.062, right=.988, top=.78, bottom=.155)
    save(fig, out/"widths.png")

    # First seed in the protocol, never selected by performance.
    from core import SEEDS, CONFIG, test_points, target
    width = CONFIG["training"]["control_width"]
    seed = SEEDS[0]
    pts = test_points(2)
    angles = np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) % 360.
    truth = target(pts, "mixed")
    fig, axes = plt.subplots(1, 2, figsize=(11.9, 3.5), sharey=True)
    extremes = []
    with np.load(out/"fits_predictions.npz", allow_pickle=False) as archive:
        for ax, model, label, col in zip(axes, ("I", "S"), ("Independent factors", "Shared factor"),
                                         (RED, BLUE)):
            pred = archive[f"main_ordinary_2_{width}_{model}_{seed}"]
            raw = pred - truth
            even = .5*(pred+np.roll(pred, len(pts)//2))-truth
            ax.axhline(0., color="#9da5ac", lw=1.)
            ax.plot(angles, raw, color=col, label="Single pass", lw=1.7)
            ax.plot(angles, even, color=INK, ls="--", label="Average of opposite inputs", lw=1.6)
            ax.scatter(np.arange(0, 360, 45), np.zeros(8), s=20, marker="o", edgecolors=INK,
                       facecolors="white", zorder=4, label="Training directions")
            extremes.extend([np.max(np.abs(raw)), np.max(np.abs(even))])
            ax.set_xticks(np.arange(0, 361, 45))
            ax.set(title=label, xlim=(-2, 362), xlabel="Angle (degrees)")
            ax.grid(axis="x")
    axes[0].set_ylim(-1.08*max(extremes), 1.08*max(extremes))
    axes[0].set_ylabel("Signed prediction error")
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles[0] = Line2D([], [], color=MUTED, lw=1.8)
    fig.legend(handles, labels, loc="upper center", ncol=3)
    fig.subplots_adjust(wspace=.06, left=.062, right=.99, top=.78, bottom=.16)
    save(fig, out/"angles.png")
