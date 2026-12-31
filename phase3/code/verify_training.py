"""Reconstruct the trial grid, metrics, endpoint checks and reference comparisons."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import RESULTS
from data import CFG, data
from train import jobs

KEY = ["seed", "task", "gate", "start", "arm"]


def close(x, y, tol=1e-10):
    np.testing.assert_allclose(x, y, rtol=tol, atol=tol, equal_nan=True)


def verify(out):
    def table(name):
        return pd.read_csv(out / name, dtype={"start": str})
    fits = table("fits.csv").set_index(KEY)
    loss = table("losses.csv.gz").set_index(KEY)
    path = table("traces.csv.gz").set_index(KEY + ["step"])
    assert list(fits.index) == list(jobs()) == list(loss.index)
    assert len(fits) == 1020 and (fits.status == "ok").all() and fits.index.is_unique
    assert path.index.is_unique and len(path) == 1020*len(CFG["snapshots"])
    assert set(path.index.get_level_values("step")) == set(CFG["snapshots"])
    for k in CFG["snapshots"]:
        close(path.xs(k, level="step").loc[fits.index, "train"], loss["s" + str(k)])
    close(loss.iloc[:, 1:].mean(axis=1) / loss.s0, fits.auc)
    close(loss.s512, fits.train)
    close(fits.test / fits.baseline, fits.relative_test)
    half = (loss.to_numpy() <= CFG["threshold"] * loss.s0.to_numpy()[:, None])
    assert np.array_equal(np.where(half.any(axis=1), half.argmax(axis=1), -1), fits.half)
    assert np.array_equal(fits.half >= 0, fits.half_test.notna())
    assert np.isfinite(loss.to_numpy()).all()
    assert (loss.to_numpy() >= 0).all()
    assert path["align"].between(-1e-14, 1+1e-14).all()
    close(path["align"] - path.mismatch, path.excess)
    final = path.xs(CFG["steps"], level="step").loc[fits.index]
    for k in ("test", "relative_test", "even", "odd", "align", "excess", "weighted", "accuracy"):
        close(fits[k], final[k])
    t = path.reset_index()
    start = t[t.step == 0]
    close(start[start.arm != "ordinary"].relative_test, 1.)
    assert not start[start.arm != "ordinary"].weighted.notna().any()
    fixed = start[start.start != "iid"]
    close(fixed.start.astype(float), fixed["align"])
    endpt = t[(t.start == "1") & (t.gate != "swiglu")]
    close(endpt["align"], 1.)
    frozen = t[t.arm == "frozen"]
    close(frozen["align"], frozen.start.astype(float))
    # A bilinear network has no odd component on any test pair at any time.
    close(t[(t.gate == "bilinear") & (t.task.isin(["energy", "interaction"]))].odd, 0.)
    main = fits.reset_index()
    keys = ["task", "gate", "seed"]
    low = main[(main.arm == "primary") & (main.start == "0.2")].set_index(keys)
    high = main[main.arm == "calibrated"].set_index(keys).loc[low.index]
    close(low.lr * low.feature_energy0, high.lr * high.feature_energy0)
    for (task, seed), frame in main.groupby(["task", "seed"]):
        ds = data(task, seed)
        assert (frame.data_sha256 == ds.digest()).all()
        close(frame[frame.arm != "ordinary"].train0, np.var(ds.y))
        close(frame.baseline, np.mean((ds.yt - ds.y.mean())**2))
    # Independent primary-effect calculation, using per-seed geometric means.
    c = pd.read_csv(out / "contrasts.csv")
    for task in CFG["tasks"]:
        for metric in ["auc", "relative_test"]:
            q = main[(main.arm == "primary") & (main.task == task)]
            p = q.pivot(index=["seed", "gate"], columns="start", values=metric)
            r = np.log((p["0.8"] / p["0.2"]).to_numpy().reshape(5, 3)).mean(axis=1)
            test = stats.ttest_1samp(r, 0.)
            ci = test.confidence_interval()
            row = c[(c.arm == "primary") & (c.task == task) & (c.gate == "pooled")
                    & (c.metric == metric)].iloc[0]
            close([row.gain, row.lo, row.hi], 100*(1-np.exp([r.mean(), ci.high, ci.low])))
            close(row.p, test.pvalue)
    print(len(fits), "fits,", len(path), "snapshots,", loss.size, "training MSEs verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    verify(p.parse_args().out)
