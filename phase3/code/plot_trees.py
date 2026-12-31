"""Plot the prespecified error differences against their actual update clocks."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, RESULTS
from forecast import risk
from trees import FORECAST, SETTINGS

INK = "#163449"
TEAL = "#007970"
ORANGE = "#c95219"
VIOLET = "#68489d"


def graph(results, output):
    tr = pd.read_csv(results / "tree_traces.csv.gz")
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.7), sharey=True)
    fig.subplots_adjust(left=.095, right=.98, bottom=.18, top=.80, wspace=.11, hspace=.45)
    fig.text(.042, .934, "Does the advantage of higher alignment reverse?", fontsize=16,
             weight="bold", color=INK)
    fig.text(.042, .875,
             "Test MSE at 0.9 minus MSE at 0.5. Negative favors 0.9. The vertical line marks the predicted crossing.",
             color="#455c6e", fontsize=10)
    for row, d in enumerate(SETTINGS["dimensions"]):
        for col, (gate, title) in enumerate(zip(SETTINGS["gates"], ["Bilinear", "ReGLU", "SwiGLU"])):
            plan = FORECAST[d, gate]
            ax = axes[row, col]
            tau = float(plan["cross"])
            ax.axvline(tau, color="#a9b2b6", lw=1.1, ls=":")
            ax.axhline(0, color="#5a6c7a", lw=1)
            block = tr[(tr.d == d) & (tr.gate == gate)]
            f = block.pivot(index=["tree", "seed", "step", "regime"],
                            columns="variant", values="test")
            dy = (f.high - f.low).reset_index(name="delta")
            for tree, color in [("path", TEAL), ("star", ORANGE)]:
                line = dy[(dy.regime == "free") & (dy.tree == tree)].groupby("step").delta.mean()
                ax.plot(line.index, line, lw=2.1, color=color, label=f"Trained, {tree}", zorder=4)
            fixed = dy[dy.regime == "frozen"].groupby("step").delta.mean()
            ax.plot(fixed.index, fixed, lw=1.8, ls="-.", color=VIOLET, label="Frozen, both trees")
            x = np.linspace(0, int(plan["late"]), 301)
            curves = []
            for arm in ("low", "high"):
                rates = {k: float(plan[arm+"_"+k]) for k in ["R", "T"]}
                curves.append(risk(float(plan["p"]), rates, x))
            ax.plot(x, curves[1]-curves[0], lw=1.65, color=INK, ls="--", label="Population forecast", zorder=6)
            ax.set_title(f"{title},  d = {d}", loc="left", fontsize=11, weight="bold", color=INK, pad=8)
            ax.set_xlim(0, int(plan["late"]))
            ax.grid(axis="y", color="#e6eced", lw=.7)
            ax.set_axisbelow(True)
            ax.spines[:].set_visible(False)
            ax.tick_params(labelsize=9, colors="#365068", length=0, pad=5)
            if row == 1:
                ax.set_xlabel("Update", fontsize=9, color="#365068")
            if col == 0:
                ax.set_ylabel("Test MSE difference", fontsize=10, color="#365068")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, frameon=False, fontsize=10,
               loc="lower center", bbox_to_anchor=(.52, .025))
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--output", type=Path, default=ROOT / "figures" / "trees.png")
    args = p.parse_args()
    graph(args.results, args.output)
