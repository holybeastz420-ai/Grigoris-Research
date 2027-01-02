"""Common constants, original training code and held-out renderer registration."""
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from pilot import CACHE, ROOT, data, net

HERE = ROOT / "gap/halfway"
RESULTS = Path(os.environ.get("HALFWAY_RESULTS", HERE/"results")).resolve()
if not RESULTS.is_relative_to(ROOT):
    raise ValueError("Keep results inside this repository")
CK = CACHE / "ck/halfway"
INPUT = HERE/"input"
for line in (INPUT/"SHA256SUMS").read_text().splitlines():
    expected, file = line.split()
    if hashlib.sha256((INPUT / file).read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Halfway input mismatch: {file}")

from halfway.input import broken  # noqa: E402

torch.set_num_threads(1)
cv2.setNumThreads(1)
DEV = ("intensity", "length", "radius", "separation", "orientation", "position")
SOURCE = ("position", "length", "orientation")
LAM = {"pilot": 10, "source": 30}
SEEDS = (0, 1, 2)
ARMS = ("unguided", "binary", "renorm", "reject")
N = 120
TRIPLET = range(3)
EXTRA = ()
if (HERE/"new_tasks.py").exists():
    from halfway import new_tasks

    EXTRA = tuple(new_tasks.TASKS)
    data.render = new_tasks.render


def stage(task):
    if task in DEV:
        return "dev"
    if task in EXTRA:
        return "holdout"
    raise ValueError(task)


def base(method, task, seed):
    if method not in LAM or (method == "source" and task not in SOURCE) or seed not in SEEDS:
        raise ValueError([method, task, seed])
    return RESULTS / stage(task) / method / f"{task}_{seed}"


def classifiers(seed):
    return [3*seed+j for j in TRIPLET]


def render(task, z, a, b):
    return np.asarray([data.render(task, v, x, y) for v, x, y in zip(z, a, b, strict=True)],
                      dtype=np.float32)


def pack(folder, name, array):
    """Atomic single-array write. Fail on accidental input/output changes."""
    name = Path(folder)/f"{name}.npz"
    if name.exists():
        np.testing.assert_array_equal(np.load(name)["x"], array)
        return
    tmp = name.with_suffix(".pending")
    with tmp.open("wb") as f:
        np.savez_compressed(f, x=array)
    tmp.replace(name)


def draw_groups(method, seed, arm):
    if arm == "unguided" or method == "pilot":
        return [-1]  # one sample set, with the whole classifier ensemble for guided pilot arms
    return classifiers(seed)


def draws(method, task, seed, arm, cid):
    x = np.load(base(method, task, seed)/f"{arm}_{cid}.npz")["x"]
    if method == "source":
        assert x.shape == (N, 16, 16, 3) and x.dtype == np.uint8
        x = (x.astype("f4")/127.5 - 1).mean(-1)
    assert x.shape == (N, 16, 16) and np.isfinite(x).all()
    return x
