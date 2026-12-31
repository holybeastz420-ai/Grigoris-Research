"""Pooled paired intervals, dose response and unforced alignment over time."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from common import ROOT, RESULTS
from data import CFG

INK = "#142e44"
MUTED = "#465d70"
COLORS = ["#334789", "#00776e", "#c35423"]
TASKS = ["Energy", "Interaction", "Mixed", "Digits"]
GATES = ["Bilinear", "ReGLU", "SwiGLU"]


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, pad=5, colors=MUTED)
    ax.set_axisbelow(True)


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def forest(results, path):
    df = pd.read_csv(results / "contrasts.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    fig.subplots_adjust(left=.13, right=.98, wspace=.18, top=.73, bottom=.21)
    fig.text(.03, .93, "A faster start depends on the update scale", fontsize=16, color=INK, weight="bold")
    fig.text(.03, .855, "Moving from 0.2 to 0.8 initial alignment. Positive values favor 0.8. Bars show paired 95% intervals.",
             fontsize=10, color=MUTED)
    for col, (metric, title) in enumerate([("auc", "Reduction in training loss area"),
                                          ("relative_test", "Reduction in final test error")]):
        ax = axes[col]
        clean(ax)
        ax.axvline(0, lw=1.2, color="#69727e", zorder=-1)
        ax.grid(axis="x", color="#e3e8ef", lw=.8)
        for arm, delta, name, color, marker in [
            ("primary", .135, "Same learning rate", COLORS[1], "o"),
            ("calibrated", -.135, "Rate adjusted for initial feature scale", COLORS[2], "D")]:
            block = df[(df.arm == arm) & (df.gate == "pooled") & (df.metric == metric)]
            b = block.set_index("task").loc[CFG["tasks"]]
            ax.errorbar(b.gain, np.arange(3, -1, -1) + delta,
                        xerr=[b.gain - b.lo, b.hi - b.gain], color=color, label=name,
                        marker=marker, ms=5.7, linestyle="none", lw=1.8, capsize=3)
        ax.set_title(title, fontsize=11, color=INK, weight="bold", pad=9, loc="left")
        ax.set_yticks(range(3, -1, -1), TASKS)
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.set_xlim((-60, 39) if col == 0 else (-50, 40))
        ax.set_ylim(-.5, 3.5)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center",
               bbox_to_anchor=(.5, .03), frameon=False, fontsize=10)
    save(fig, path / "training.png")


def paths(results, output):
    d = pd.read_csv(results / "traces.csv.gz", dtype={"start": str})
    s = d[d.start == "iid"].pivot(index=["task", "gate", "step", "seed"],
                                 columns="arm", values="excess")
    effect = (s.primary - s.shuffle).groupby(["task", "gate", "step"]).mean()
    levels = d[(d.arm == "primary") & (d.start != "iid") & (d.step == CFG["steps"])].copy()
    levels["rho"] = levels.start.astype(float)
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.1), sharey="row")
    fig.subplots_adjust(left=.09, right=.98, bottom=.15, top=.80, wspace=.13, hspace=.41)
    fig.text(.04, .94, "Alignment during training and error after training", fontsize=16,
             color=INK, weight="bold")
    fig.text(.04, .88, "Top panels start from independent rows. Bottom panels vary initial angles. Lines average five seeds.",
             fontsize=10, color=MUTED)
    for col, (task, lab) in enumerate(zip(CFG["tasks"], TASKS)):
        a, b = axes[:, col]
        a.set_title(lab, loc="left", fontsize=11, color=INK, weight="bold")
        for ax in (a, b):
            clean(ax)
            ax.axhline(0, lw=1.0, color="#828995", zorder=-1)
            ax.grid(axis="y", lw=.75, color="#e6ebef")
        for gate, color, name in zip(CFG["gates"], COLORS, GATES):
            line = effect.loc[task, gate]
            a.plot(line.index, line, color=color, lw=2, label=name)
            z = levels[(levels.gate == gate) & (levels.task == task)]
            table = z.pivot(index="seed", columns="rho", values="relative_test")
            gain = 100*(1-np.exp(np.log(table.div(table[.2], axis=0)).mean(axis=0)))
            b.plot(gain.index[:-1], gain.values[:-1], color=color, lw=2, marker="o", ms=4)
            b.plot(gain.index[-2:], gain.values[-2:], color=color, ls=":", lw=1.5)
            b.scatter(1., gain.values[-1], color="white", edgecolor=color, s=25, zorder=3)
        a.set_xticks([0, 128, 256, 512])
        a.set_xlabel("Update", fontsize=9, color=MUTED)
        a.set_xlim(-8, 520)
        b.set_xticks([0, .2, .4, .6, .8, 1.])
        b.set_xlabel("Initial absolute cosine", fontsize=9, color=MUTED)
        b.yaxis.set_major_formatter(PercentFormatter(100, 0))
        if col == 0:
            a.set_ylabel("Excess cosine above\nshuffled labels", color=MUTED, fontsize=10)
            b.set_ylabel("Test error reduction\nrelative to 0.2", color=MUTED, fontsize=10)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(.35, .01), loc="lower center")
    fig.text(.59, .037, "Open circles show the excluded parallel endpoint.", color=MUTED, fontsize=9)
    save(fig, output / "trajectories.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    args = p.parse_args()
    forest(args.results, args.out)
    paths(args.results, args.out)
