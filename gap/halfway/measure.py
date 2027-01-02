"""Frozen geometric judges. No classifier logits or fitted image models enter."""
import itertools
from functools import lru_cache

import cv2
import numpy as np
import pandas as pd

from halfway.protocol import data, N

LIMIT = .06
FAILURES = ("middle", "valid_side", "undetected", "extra", "too_few", "mixed", "short", "unresolved")


def stamp_info(template):
    y, x = np.where(template != -1.)
    if not len(y):
        raise ValueError("An empty reference is not a valid template.")
    u, v = x.min(), y.min()
    return u, v, template[v:y.max()+1, u:x.max()+1].copy()


def translated(task, lib):
    """Deduplicate exact stamps. Keep z ordering to break ties as in the pilot."""
    images, z = lib
    unique = {}
    for frame, value in zip(images.reshape(-1, 16, 16), z, strict=True):
        x, y, patch = stamp_info(frame)
        lock = x if task == "position" else None
        key = (value, lock, patch.shape, patch.tobytes())
        unique[key] = patch
    n = sum((17-im.shape[0]) * (1 if x is not None else 17-im.shape[1])
            for (_, x, _, _), im in unique.items())
    frames = np.full((n, 16, 16), -1., dtype="f4")
    target = np.empty(n)
    i = 0
    for (value, x, _, _), patch in unique.items():
        h, w = patch.shape
        for a in range(17-h):
            for b in [x] if x is not None else range(17-w):
                frames[i, a:a+h, b:b+w] = patch
                target[i] = value
                i += 1
    assert i == n
    return frames.reshape(n, -1), target


@lru_cache(1)
def libraries(task):
    strict = data.library(task)
    return strict, translated(task, strict)


def match(x, lib):
    """Tiled equivalent of the uploaded judge with first-argmin tie breaking."""
    keys, values = lib
    assert x.dtype == keys.dtype == np.float32
    x = x.reshape(len(x), 256)
    best = np.full(len(x), np.inf, dtype="f4")
    arg = np.full(len(x), -1, dtype="i8")
    for i in range(0, len(keys), 8192):
        ref = keys[i:i+8192]
        val, error, _ = data.judge(x, (ref, np.arange(len(ref))), LIMIT)
        use = error < best
        best[use] = error[use]
        arg[use] = val[use]+i
    assert (arg >= 0).all()
    return values[arg], best, best < LIMIT


def batches(x, lib, n=N):
    res = [match(x[i:i+n], lib) for i in range(0, len(x), n)]
    return tuple(np.concatenate(y) for y in zip(*res, strict=True))


@lru_cache(1)
def free_bars():
    # Exact lattice from probe3.py
    images, labels = [], []
    for theta, length, a, b in itertools.product(np.linspace(-15, 105, 25),
                                                 np.linspace(3, 13, 11),
                                                 np.linspace(-2, 2, 7),
                                                 np.linspace(-2, 2, 7)):
        images.append(2*data.down(data.bar(8+a, 8+b, length, 2.5, np.deg2rad(theta))*1.)-1)
        labels.append((theta, length))
    return np.array(images, dtype="f4").reshape(-1, 256), np.array(labels)


def mixed(mask):
    """At least two well-filled near-orthogonal strips with sufficient union."""
    win = np.lib.stride_tricks.sliding_window_view
    h = win(mask, (2, 5)).sum((2, 3))
    v = win(mask, (5, 2)).sum((2, 3))
    ha, va = np.argwhere(h >= 8), np.argwhere(v >= 8)
    for i, j in ha:
        for k, l in va:
            common = mask[max(i, k):min(i+2, k+5), max(j, l):min(j+5, l+2)].sum()
            if h[i, j]+v[k, l]-common >= 13:
                return True
    return False


def count(mask):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("u1"), connectivity=8)
    return int((stats[1:, cv2.CC_STAT_AREA] >= 3).sum())


def expected_count(task):
    if task == "separation":
        return 2
    from halfway.protocol import EXTRA
    if task in EXTRA:
        from halfway.new_tasks import COUNTS
        return COUNTS[task]
    return 1


def judge(task, x, *, detail=True):
    x = np.ascontiguousarray(x, dtype="f4")
    assert x.shape[1:] == (16, 16) and np.isfinite(x).all()
    cols = {}
    for prefix, lib in zip(("strict", "shift"), libraries(task), strict=True):
        z, error, valid = batches(x, lib)
        mid = valid & (z > .25) & (z < .75)
        cols.update({prefix+"_z": z, prefix+"_err": error, prefix+"_valid": valid, prefix: mid})
    assert np.all(cols["shift_err"] <= cols["strict_err"]+2.e-5)
    if not detail:
        return pd.DataFrame(cols)

    gray = ((x+1)/2).clip(0, 1)
    masks = gray > (.125 if task == "intensity" else .4)
    objects = np.array([count(m) for m in masks])
    target = expected_count(task)
    mix = np.zeros(len(x), dtype=bool)
    short = np.zeros(len(x), dtype=bool)
    if task == "orientation":
        mix = np.array([mixed(m) for m in masks])
        params, e, valid = batches(x, free_bars())
        short = valid & (params[:, 1] <= 8)
        cols.update(free_angle=params[:, 0], free_length=params[:, 1], free_error=e,
                    free_valid=valid, free_tilted=valid & (params[:, 0] > 25) & (params[:, 0] < 65))
    cols.update(objects=objects, expected=target, wrong_count=objects != target,
                no_detection=objects == 0, extra_count=objects > target,
                two_instead_of_one=(objects == 2) & (target == 1),
                too_few_visible=(objects > 0) & (objects < target), mixed_evidence=mix,
                short_evidence=short, peak=gray.max((1, 2)), mass=gray.sum((1, 2)))
    for prefix in ("strict", "shift"):
        cols[prefix+"_counted"] = cols[prefix] & (objects == target)
        cases = [cols[prefix], cols[prefix+"_valid"], objects == 0, objects > target,
                 objects < target, mix, short]
        cols[prefix+"_case"] = np.select(cases, FAILURES[:-1], default=FAILURES[-1])
    return pd.DataFrame(cols)
