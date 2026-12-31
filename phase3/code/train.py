"""Run the fixed paired sweep with deterministic CPU jobs."""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import RESULTS, write_table
from data import CFG, data
from gated import Adam, feature_energy, features, gd, geometry, init, test_predictions, train_state


def jobs():
    for seed, task, gate in itertools.product(CFG["seeds"], CFG["tasks"], CFG["gates"]):
        for rho in CFG["starts"]:
            yield seed, task, gate, rho, "primary"
        for control in CFG["controls"]:
            if control == "calibrated":
                starts = [CFG["contrast"][1]]  # Low arm exactly reused from primary.
            elif control == "shuffle":
                starts = ["iid"]
            else:
                starts = CFG["contrast"]
            for rho in starts:
                yield seed, task, gate, rho, control


def evaluate(ds, w, gate, b, baseline):
    f, rev = test_predictions(ds.xt, w, gate, b, ds.even is not None)
    mse = np.mean((f - ds.yt)**2)
    return dict(test=mse, relative_test=mse/baseline,
                even=np.mean(((f + rev)/2 - ds.even)**2) if rev is not None else np.nan,
                odd=np.mean(((f - rev)/2 - ds.odd)**2) if rev is not None else np.nan,
                accuracy=np.mean((f >= 0) == (ds.yt > 0)) if ds.split is not None else np.nan)


def run(args):
    seed, task, gate, rho, arm = args
    key = dict(seed=seed, task=task, gate=gate, start=rho, arm=arm)
    ds = data(task, seed)
    y = ds.y if arm != "shuffle" else np.random.default_rng([seed, 405]).permutation(ds.y)
    baseline = np.mean((ds.yt - y.mean())**2)
    frozen = arm == "frozen"
    width = CFG["width"] * (2 if arm == "wide" else 1)
    readout = CFG["ordinary_readout_std"] if arm == "ordinary" else 0.
    w = init(seed, CFG["d"], width, rho, readout)
    lr = CFG["adam_lr"] if arm == "adam" else CFG["gd_lr"]
    if arm == "calibrated":
        ref = init(seed, CFG["d"], width, CFG["contrast"][0])
        lr *= feature_energy(features(ds.x, ref, gate)) / feature_energy(features(ds.x, w, gate))
    opt = Adam(w, lr, CFG["betas"], CFG["epsilon"]) if arm == "adam" else None
    trace, losses = [], []
    half, half_test, half_mse = -1, np.nan, np.nan
    status = "ok"
    for k in range(CFG["steps"] + 1):
        mse, b, h, grad = train_state(ds.x, y, w, gate, gradients=k < CFG["steps"], frozen=frozen)
        losses.append(mse)
        if not np.isfinite(mse):
            status = f"nonfinite_step_{k}"
            break
        crossing = half < 0 and mse <= CFG["threshold"] * losses[0]
        if k in CFG["snapshots"] or crossing:
            test = evaluate(ds, w, gate, b, baseline)
            if crossing:
                half, half_test, half_mse = k, test["relative_test"], mse / losses[0]
            if k in CFG["snapshots"]:
                trace.append(dict(**key, step=k, train=mse, intercept=b, **test, **geometry(w, h)))
        if grad is not None:
            if opt:
                opt.step(w, grad)
            else:
                gd(w, grad, lr)
    ok = status == "ok"
    end = trace[-1] if ok else {}
    metrics = dict(**key, status=status, width=width, lr=lr,
                   train0=losses[0], train=losses[-1], baseline=baseline,
                   auc=np.mean(losses[1:])/losses[0] if ok else np.nan,
                   half=half, half_test=half_test, half_fraction=half_mse,
                   data_sha256=ds.digest())
    for name in ["test", "relative_test", "even", "odd", "accuracy", "align", "weighted", "excess"]:
        metrics[name] = end.get(name, np.nan)
    for name in ["align", "excess", "feature_energy"]:
        metrics[name + "0"] = trace[0][name] if trace else np.nan
    losses.extend([np.nan] * (CFG["steps"] + 1 - len(losses)))
    lossrow = {**key, **{f"s{k}": f"{e:.12g}" for k, e in enumerate(losses)}}
    return metrics, trace, lossrow


def sweep(out, workers):
    cases = list(jobs())
    assert len(cases) == len(set(cases)) == 1020
    totals, records, losses = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (summary, trace, curve) in enumerate(pool.map(run, cases), 1):
            totals.append(summary)
            records.extend(trace)
            losses.append(curve)
            if i % 60 == 0:
                print(f"{i}/{len(cases)} fits", flush=True)
    write_table(out / "fits.csv", totals)
    write_table(out / "traces.csv.gz", records)
    write_table(out / "losses.csv.gz", losses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    parser.add_argument("--workers", type=int, default=3)
    opts = parser.parse_args()
    sweep(opts.out, opts.workers)
