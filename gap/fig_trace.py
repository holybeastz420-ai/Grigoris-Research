"""Make the pilot mechanism plate from fixed draws and saved traces."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fit import sample_path
from pilot import RESULTS, ROOT

INK = "#172c3b"
GREEN = "#007f75"
RED = "#b3402d"
PALE = "#dfe6eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": "#9baeb7", "xtick.color": INK, "ytick.color": INK,
                     "font.size": 10, "axes.spines.right": False, "axes.spines.top": False})


def display():
    fig = plt.figure(figsize=(11.5, 6.15))
    fig.text(.045, .934, "The pilot loses the dot during sampling", fontsize=18, weight="bold")
    fig.text(.045, .886, "Position  •  16 × 16 pixels  •  one fitted U-Net  •  same 160 initial noise fields",
             color="#496273", fontsize=11)
    folder = RESULTS / "conflict"
    samples = [("Unguided", "pilot", "u"), ("Both classes, w = 2", "pilot", "2"),
               ("Exact posterior, w = 2", "exact", "2")]
    layout = fig.add_gridspec(nrows=1, ncols=2, left=.045, right=.956, top=.74, bottom=.205,
                             width_ratios=(1.2, 1), wspace=.32)
    fig.text(.045, .796, "A    First six outputs, in order", weight="bold", fontsize=12)
    fig.text(.57, .796, "B    Brightest pixel of the predicted image", weight="bold", fontsize=12)
    sub = layout[0].subgridspec(3, 6, wspace=.08, hspace=.56)
    for i, (title, arch, mode) in enumerate(samples):
        img = np.load(sample_path(arch, "position", 0, mode))
        row = pd.read_csv(folder / (f"{arch}_position_0.csv" + (".gz" if arch == "pilot" else "")))
        row = row[row["mode"].astype(str) == mode]
        for j in range(6):
            ax = fig.add_subplot(sub[i, j])
            ax.imshow(img[j], vmin=-1., vmax=1., interpolation="nearest", cmap="gray")
            ax.set_axis_off()
            if j == 0:
                ax.text(0., 1.09, title, transform=ax.transAxes, fontsize=10, weight="bold")
            if j == 5:
                ax.text(1., 1.09, f"{int(row.valid.sum())} valid     {int(row.middle.sum())} middle",
                        transform=ax.transAxes, ha="right", fontsize=9,
                        color=RED if mode == "2" and arch == "pilot" else INK)
    trace = pd.read_csv(folder / "pilot_position_0_branches.csv.gz")
    guided = trace[trace.branch == "guided"]
    ax = fig.add_subplot(layout[1])
    ax.grid(axis="y", color=PALE, linewidth=.8)
    for tag, color, title in [("true", GREEN, "Exact on neural inputs"),
                              ("learned", RED, "Trained U-Net")]:
        groups = guided.groupby("step")[tag+"_peak"]
        med = groups.median()
        ax.plot(med.index, med, marker="o", lw=2.2, color=color, label=title, ms=4)
        ax.fill_between(med.index, groups.quantile(.25), groups.quantile(.75),
                        alpha=.11, color=color, lw=0)
    ax.axhline(.5, lw=1., ls="--", color="#7d8f9c")
    ax.set(xlim=(-.5, 39.5), ylim=(0., 1.1), xticks=[0, 8, 16, 24, 32, 39],
           yticks=[0., .25, .5, .75, 1.], xlabel="Denoising step  (noise decreases →)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(.045, .068, "A   Validity and middle counts use the pilot template test. A valid endpoint still misses the middle.", fontsize=9)
    fig.text(.045, .034, "B   Weight 2, median and middle 50% of draws. The exact calculation here reads the U-Net’s noisy inputs at every step.", fontsize=9)
    fig.savefig(ROOT / "gap/figures/position-trace.png", dpi=180)
    fig.savefig(ROOT / "tmp/gap/trace-preview.png", dpi=84)
    plt.close(fig)


if __name__ == "__main__":
    display()
