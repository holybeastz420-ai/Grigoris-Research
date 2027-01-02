"""Fixed sample strips and training-seed means on independent geometric judges."""
import argparse
from math import ceil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from halfway.protocol import ARMS, DEV, EXTRA, HERE, RESULTS, SOURCE, data, draw_groups, draws

NAMES = {"intensity": "Brightness", "radius": "Size", "separation": "Two-dot spacing",
         "orientation": "Rotation", "length": "Length", "position": "Position"}
ARMLABELS = {"binary": "Two classes", "renorm": "Reject term off", "reject": "Full reject",
             "unguided": "Unguided"}
NAVY = "#152f43"
TEAL = "#006f6a"
ALT = "#657585"


def display_name(task):
    return NAMES.get(task, task.replace("_", " ").capitalize())


def grid(method, stage, folder):
    tasks = EXTRA if stage == "holdout" else DEV if method == "pilot" else SOURCE
    summary = pd.read_csv(RESULTS/stage/"rates.csv")
    summary = (summary[summary.method == method].set_index(["task", "arm", "metric"])
               .sort_index())
    ncol = 2 if len(tasks) > 3 else 1
    nrow = ceil(len(tasks)/ncol)
    fig = plt.figure(figsize=(7*ncol, 3.85*nrow+1.4), dpi=150)
    width, height = fig.get_size_inches()
    fig.text(.03, 1-.41/height,
             "How often did guidance produce a physical middle?",
             color=NAVY, size=16 if ncol == 1 else 20, weight="bold")
    note = ("Pilot, weight 10" if method == "pilot" else "Scaled DDPM, weight 30")
    fig.text(.03, 1-.71/height, note+"    /    First six draws at seed 0    /    Rates average three fits",
             size=10, color=ALT)
    for k, task in enumerate(tasks):
        left, top = (k % ncol)*7, height-.97-(k//ncol)*3.85
        ax = fig.add_axes([(left+.18)/width, (top-3.6)/height, 6.64/width, 3.6/height])
        ax.set_xlim(0, 6.64)
        ax.set_ylim(3.6, 0)
        ax.axis("off")
        ax.plot([0, 6.64], [.02, .02], lw=.7, color="#cad4dc")
        ax.text(.05, .41, display_name(task), color=NAVY, weight="bold", size=13)
        for j, (z, label) in enumerate(zip((.1, .5, .9), ("End A", "Goal", "End B"), strict=True)):
            x = 2.67+j*.72
            ax.imshow(data.render(task, z, .5, .5), vmin=-1, vmax=1, cmap="gray",
                      interpolation="nearest", extent=[x, x+.49, .57, .08])
            ax.text(x+.245, .73, label, ha="center", weight="bold" if j == 1 else "normal",
                    color=TEAL if j == 1 else ALT, size=8.5)
        for x, label in [(5.17, "Strict"), (6.06, "Shift OK")]:
            ax.text(x, .73, label, size=9, color=ALT, ha="center")
        for r, arm in enumerate(ARMS):
            y = .84 + r*.655
            col = TEAL if arm == "reject" else NAVY
            ax.text(.05, y+.34, ARMLABELS[arm], va="center",
                    weight="bold" if arm == "reject" else "normal", size=10, color=col)
            images = draws(method, task, 0, arm, draw_groups(method, 0, arm)[0])
            for j, im in enumerate(images[:6]):
                x = 1.28+j*.57
                ax.imshow(im, vmin=-1, vmax=1, cmap="gray", interpolation="nearest",
                          extent=[x, x+.54, y+.54, y])
            for x, metric in [(5.17, "strict"), (6.06, "shift")]:
                mean = summary.loc[(task, arm, metric), "mean"]
                ax.text(x, y+.34, f"{mean:.1f}%", size=11, ha="center", va="center",
                        weight="bold" if arm == "reject" else "normal", color=col)
    sub = ("Source strips use classifier 0. " if method == "source" else "")
    fig.text(.03, .23/height, sub+"Only the nuisance position may shift. All draws count, including failures.",
             size=9, color=ALT)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder/f"{stage}_{method}.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["dev", "holdout"])
    a = p.parse_args()
    for method in (["pilot", "source"] if a.stage == "dev" else ["pilot"]):
        grid(method, a.stage, RESULTS.parent/"figures")
