"""Rebuild the layer profiles from the saved tables without loading any model."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ROOT, RESULTS


def draw(results, output):
    layers = pd.read_csv(results / "checkpoint_layers.csv")
    models = layers.model.unique()
    fig, axes = plt.subplots(1, len(models), figsize=(11, 4.0), sharey=True)
    fig.subplots_adjust(left=.073, bottom=.25, right=.983, top=.74, wspace=.11)
    fig.text(.04, .93, "Gate and value directions within each layer", color="#12283c",
             fontsize=16, weight="bold", va="top")
    fig.text(.04, .84, "The horizontal axis follows network depth. Each curve uses one frozen checkpoint.",
             color="#425468", fontsize=10, va="top")
    for j, (model, ax) in enumerate(zip(models, axes)):
        f = layers[(layers.model == model) & (layers.basis == "folded")]
        r = layers[(layers.model == model) & (layers.basis == "raw")]
        x = f.layer.values + 1
        ax.set_title(model, loc="left", color="#183448", fontsize=11, weight="bold")
        ax.grid(axis="y", color="#e2e8ef", lw=.8)
        ax.set_axisbelow(True)
        ax.plot(x, f["mean"], color="#106c71", lw=2.3, label="Matched with RMSNorm")
        ax.plot(x, r["mean"], color="#cc5b24", lw=1.6, ls="--", label="Matched as stored")
        ax.plot(x, f.mismatch, color="#364775", lw=1.7, label="Mismatched with RMSNorm")
        ax.plot(x, f.isotropic, color="#787b81", lw=1.4, ls=":", label="Isotropic random")
        ax.set_xlim(1, x[-1])
        ticks = [1] + list(range(6, x[-1] - 2, 6)) + [int(x[-1])]
        ax.set_xticks(ticks)
        ax.set_ylim(bottom=0)
        ax.tick_params(length=0, pad=5, labelsize=9, colors="#34485b")
        ax.spines[:].set_visible(False)
        if j == 0:
            ax.set_ylabel("Mean absolute cosine", color="#34485b")
        ax.set_xlabel("Layer (1-based)", color="#34485b", fontsize=9)
    ymax = np.ceil(10 * layers["mean"].max()) / 10
    axes[0].set_ylim(0, ymax + .01)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center",
               bbox_to_anchor=(.5, .01), frameon=False, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--output", type=Path, default=ROOT / "figures" / "checkpoints.png")
    args = ap.parse_args()
    draw(args.results, args.output)
