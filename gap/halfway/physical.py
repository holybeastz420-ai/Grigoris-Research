"""Post-calibration necessary conditions, separate from all frozen outcomes."""
import argparse

import cv2
import numpy as np
import pandas as pd

from halfway.batch import tasks
from halfway.controls import calibration_images, csv
from halfway.protocol import ARMS, DEV, RESULTS, SEEDS, base, draw_groups, draws

DEST = RESULTS/"dev"


def min_width(im):
    pts = np.argwhere(im > .4).astype(np.int32)
    if len(pts) <= 2:
        return 0.
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float64)
    if len(hull) <= 2:
        return 0.
    edges = np.roll(hull, 1, axis=0)-hull
    normals = edges[:, ::-1]*[-1, 1]/np.linalg.norm(edges, axis=1, keepdims=True)
    widths = np.ptp(hull @ normals.T, axis=0)
    return widths.min()


def inspect(task, x, scores):
    gray = ((x+1)/2).clip(0, 1)
    col = gray.max(1)
    bright = col > .75
    nbright = bright.sum(1)
    span = np.maximum(0, (bright.shape[1]-1)-bright.argmax(1)-bright[:, ::-1].argmax(1))
    partial = ((col > .25) & (col < .75)).sum(1)
    width = np.zeros(len(gray))
    if task == "orientation":
        width = np.array([min_width(im) for im in gray])
    wide = width > 2.5+np.sqrt(2)+1.e-8
    flag = scores.wrong_count.to_numpy().copy()
    if task != "intensity":
        flag |= nbright == 0
    if task == "length":
        flag |= (partial > 2) | (nbright < 4)
    if task == "separation":
        flag |= span < 5
    flag |= wide
    out = scores.copy().reset_index(drop=True)
    np.testing.assert_allclose(gray.max((1, 2)), out.peak, atol=1.e-6)
    np.testing.assert_allclose(gray.sum((1, 2)), out.mass, rtol=1.e-5, atol=1.e-5)
    out["width"] = width
    out["bright_columns"] = nbright
    out["bright_span"] = span
    out["partial_columns"] = partial
    out["wide"] = wide
    out["wide_and_mixed"] = wide & out.mixed_evidence
    out["physical_flag"] = flag
    for prefix in ["strict", "shift"]:
        out[prefix+"_unflagged"] = out[prefix] & ~flag
    return out


def aggregate(frame, keys):
    g = frame.groupby(keys)
    tab = g[["strict", "strict_unflagged", "shift", "shift_unflagged", "physical_flag",
             "wide", "mixed_evidence", "wide_and_mixed"]].sum()
    tab["n"] = g.size()
    return tab.reset_index()


def controls():
    rows = []
    for task in DEV:
        scores = pd.read_csv(DEST/"calibration"/f"{task}.csv.gz")
        for label, images in calibration_images(task).items():
            rows.append(inspect(task, images, scores[scores.test == label]))
    all_rows = pd.concat(rows)
    tab = aggregate(all_rows, ["task", "test"])
    csv(tab, DEST/"physical_controls.csv")
    print(tab[tab.test.isin(["middle", "blend", "elbow"])].to_string(index=False))


def samples():
    rows = []
    for method, task in tasks("dev"):
        for seed in SEEDS:
            folder = base(method, task, seed)
            scores = pd.read_csv(folder/"scores.csv.gz")
            for arm in ARMS:
                for cid in draw_groups(method, seed, arm):
                    group = scores[(scores.arm == arm) & (scores.cid == cid)].sort_values("sample")
                    rows.append(inspect(task, draws(method, task, seed, arm, cid), group))
    full = pd.concat(rows)
    csv(full[["method", "task", "seed", "arm", "cid", "sample", "width", "bright_columns",
              "bright_span", "partial_columns", "wide", "wide_and_mixed", "physical_flag",
              "strict_unflagged", "shift_unflagged"]], DEST/"physical_detail.csv.gz")
    csv(aggregate(full, ["method", "task", "seed", "arm"]), DEST/"physical.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    if args.controls:
        controls()
    else:
        samples()
