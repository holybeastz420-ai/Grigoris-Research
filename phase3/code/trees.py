"""The single held-out forecast test. Fit separate free and readout-only networks."""
import argparse
import csv
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from common import HERE, RESULTS, write_table
from gated import features, gd, init, train_state, unit

SETTINGS = json.loads((HERE / "trees.json").read_text())
with (RESULTS / "forecast.csv").open() as file:
    FORECAST = {(int(r["d"]), r["gate"]): r for r in csv.DictReader(file)}


def cases():
    return itertools.product(*(SETTINGS[key] for key in
        ("dimensions", "gates", "trees", "seeds", "regimes", "variants")))


def schedule(row):
    times = {round(j*float(row["cross"])/12) for j in range(1, 25)}
    return sorted(times | {0, 1, int(row["late"])})


@lru_cache(maxsize=4)
def dataset(seed, d, tree):
    n, t = SETTINGS["train"], SETTINGS["test"]
    x = np.random.default_rng([seed, 701, d]).standard_normal((n+t, d))
    if tree == "path":
        edges = (x[:, :-1] * x[:, 1:]).sum(axis=1)
    elif tree == "star":
        edges = x[:, 0] * x[:, 1:].sum(axis=1)
    else:
        raise ValueError(tree)
    y = ((x*x).sum(axis=1) - d + 2*edges) / np.sqrt(6*d-4)
    digest = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
    return x[:n], y[:n], x[n:], y[n:], digest


def test_error(x, y, w, gate, b, stored):
    scale = 1/np.sqrt(len(w.a))
    if stored is None:
        # Small blocks keep the working set bounded even during parallel fits.
        raw = np.concatenate([features(block, w, gate) @ w.a for block in np.split(x, 32)])
    else:
        raw = stored @ w.a
    err = scale*raw + b - y
    return err.dot(err)/len(y)


def fit(job):
    d, gate, tree, seed, regime, variant = job
    key = dict(d=d, gate=gate, tree=tree, seed=seed, regime=regime, variant=variant)
    path = FORECAST[d, gate]
    times = schedule(path)
    rho = SETTINGS["low" if variant == "low" else "high"]
    lr = float(path["high_lr" if variant == "high" else "low_lr"])
    x, y, xt, yt, digest = dataset(seed, d, tree)
    m = SETTINGS["width"]
    w = init(seed, d, m, rho)
    g0, v0 = w.g.copy(), w.v.copy()
    fixed = regime == "frozen"
    if fixed:
        h = features(x, w, gate)
        ht = features(xt, w, gate)
    else:
        ht = None
    records, losses = [], []
    status = "ok"
    for step in range(times[-1]+1):
        if fixed:
            raw = (h @ w.a)/np.sqrt(m)
            b = (y - raw).mean()
            r = raw + b - y
            mse = r.dot(r) / len(x)
            da = h.T @ ((r-r.mean()) / (np.sqrt(m)*len(x)))
        else:
            mse, b, h, grad = train_state(x, y, w, gate, gradients=step < times[-1])
        losses.append(mse)
        if not np.isfinite(mse):
            status = "nonfinite_train"
            break
        if step in times:
            test = test_error(xt, yt, w, gate, b, ht)
            align = np.abs(np.einsum("ij,ij->i", unit(w.g), unit(w.v))).mean()
            shift = (np.sum((w.g-g0)**2) + np.sum((w.v-v0)**2))/(2*m)
            records.append(dict(**key, step=step, train=mse, test=test, intercept=b,
                                align=align, read_rms_change=np.sqrt(shift),
                                norm_a=np.linalg.norm(w.a)))
            if not np.isfinite(test):
                status = "nonfinite_test"
                break
        if step < times[-1]:
            if fixed:
                w.a[:] -= lr*da
            else:
                gd(w, grad, lr)
    values = {r["step"]: r["test"] for r in records}
    summary = dict(**key, status=status, rho=rho, lr=lr,
                   steps=len(losses)-1, data_sha256=digest,
                   early_mse=values.get(int(path["early"]), np.nan),
                   late_mse=values.get(int(path["late"]), np.nan),
                   align=records[-1]["align"] if records else np.nan)
    return summary, records, losses


def run(out, workers):
    jobs = list(cases())
    assert len(set(jobs)) == len(jobs) == 360
    fits, traces, curves = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (row, snaps, losses) in enumerate(pool.map(fit, jobs), 1):
            fits.append(row)
            traces.extend(snaps)
            keys = list(row)[:6]
            curves.extend(dict(**{k: row[k] for k in keys}, step=k, train=v)
                          for k, v in enumerate(losses))
            if i % 15 == 0:
                print(f"{i}/360 fits through {row['d']}D {row['gate']} {row['tree']}", flush=True)
    write_table(out / "tree_fits.csv", fits)
    write_table(out / "tree_traces.csv.gz", traces)
    write_table(out / "tree_losses.csv.gz", curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path, default=RESULTS)
    args = p.parse_args()
    run(args.out, args.workers)
