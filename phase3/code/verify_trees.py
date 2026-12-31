"""Audit the new test independently from the training and scoring code."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from common import RESULTS
from trees import FORECAST, SETTINGS, cases, dataset, schedule

KEY = ["d", "gate", "tree", "seed", "regime", "variant"]


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-10, equal_nan=True)


def verify(out):
    fits = pd.read_csv(out / "tree_fits.csv").set_index(KEY)
    trace = pd.read_csv(out / "tree_traces.csv.gz").set_index(KEY + ["step"])
    loss = pd.read_csv(out / "tree_losses.csv.gz").set_index(KEY + ["step"])
    assert fits.index.is_unique and trace.index.is_unique and loss.index.is_unique
    assert list(fits.index) == list(cases()) and len(fits) == 360 and (fits.status == "ok").all()
    assert len(loss) == sum(fits.steps+1)
    assert np.isfinite(trace.test).all() and np.isfinite(loss.train).all()
    close(trace.train, loss.loc[trace.index].train)
    assert ((loss.train >= 0).all() and (trace.test >= 0).all())
    a = trace.reset_index()
    init = trace.xs(0, level="step").loc[fits.index]
    close(init["align"], fits.rho)
    close(init.norm_a, 0)
    close(init.read_rms_change, 0)
    close(a[a.regime == "frozen"].read_rms_change, 0)
    assert (a[(a.regime == "free") & (a.step > 1)].read_rms_change > 0).all()
    frame = fits.reset_index()
    for (d, seed, tree), rows in frame.groupby(["d", "seed", "tree"]):
        assert len(rows) == 18
        x, y, xt, yt, digest = dataset(seed, d, tree)
        assert x.shape == (2048, d) and xt.shape == (8192, d)
        # Independent construction from a matrix; no reuse of the edge formula.
        mat = np.eye(d)
        for i in range(1, d):
            j = (i-1) * (tree == "path")
            mat[i, j] = mat[j, i] = 1.
        for X, Y in [(x, y), (xt, yt)]:
            close(((X @ mat * X).sum(axis=1) - np.trace(mat))/np.sqrt(2*np.trace(mat @ mat)), Y)
        assert (rows.data_sha256 == digest).all()
        which = init.loc[rows.set_index(KEY).index]
        close(which.train, y.var())
        close(which.test, np.mean((yt-y.mean())**2))
    for (d, gate), plan in FORECAST.items():
        df = frame[(frame.d == d) & (frame.gate == gate)].set_index(KEY)
        for variant in SETTINGS["variants"]:
            part = df.xs(variant, level="variant")
            expected = float(plan["high_lr" if variant == "high" else "low_lr"])
            close(part.lr, expected)
        snapshots = schedule(plan)
        assert (df.steps == int(plan["late"])).all()
        hist = a[(a.d == d) & (a.gate == gate)]
        assert set(hist.step) == set(snapshots) and len(hist) == len(df)*len(snapshots)
        for t in ("early", "late"):
            close(df[t+"_mse"], trace.xs(int(plan[t]), level="step").loc[df.index].test)

    cells = pd.read_csv(out / "tree_cells.csv")
    assert len(cells) == 48
    for rec in cells.itertuples():
        w = a[(a.d == rec.d) & (a.gate == rec.gate) & (a.tree == rec.tree)
              & (a.regime == rec.regime)]
        per = w.pivot(index=["step", "seed"], columns="variant", values="test")
        high = per.high if rec.rate == "normalized" else per.common_high
        arr = (high - per.low).unstack()
        avg = arr.mean(axis=1)
        plan = FORECAST[rec.d, rec.gate]
        e, l = int(plan["early"]), int(plan["late"])
        close([avg[e], avg[l]], [rec.early, rec.late])
        assert rec.signs == sum((arr.loc[e] < 0) & (arr.loc[l] > 0))
        assert rec.reverse == int(avg[e] < 0 and avg[l] > 0 and rec.signs >= 4)
        crossing = np.nan
        for left, right in zip(avg.index[:-1], avg.index[1:]):
            if left >= e and avg[left] < 0 <= avg[right] and (avg.loc[right:] >= 0).all():
                crossing = np.interp(0, [avg[left], avg[right]], [left, right])
                break
        close(crossing, rec.crossing)
        if rec.rate == "normalized":
            assert rec.timed == int(rec.reverse and abs(crossing/float(plan["cross"]) - 1) <= .25)

    aggregate = pd.read_csv(out / "tree_aggregate.csv")
    for row in aggregate.itertuples():
        sub = cells[(cells.regime == row.regime) & (cells.rate == row.rate)]
        assert row.reversals == sub.reverse.sum() and len(sub) == 12
        if row.rate == "normalized":
            assert row.timed == sub.timed.sum()
            z = sub.pivot(index=["d", "gate", "forecast"], columns="tree", values="crossing")
            gap = abs(z.star-z.path)/z.index.get_level_values("forecast")
            assert row.topology == (gap <= .25).sum()
        for label in ("early", "late"):
            w = frame[frame.regime == row.regime].groupby(["seed", "variant"])[label+"_mse"].mean().unstack()
            diff = (w.high if row.rate == "normalized" else w.common_high) - w.low
            ci = ttest_1samp(diff, 0.).confidence_interval()
            close([diff.mean(), ci.low, ci.high],
                  [getattr(row, label+s) for s in ("", "_lo", "_hi")])
    print("Verified", len(fits), "fits,", len(trace), "snapshots,", len(loss), "training losses")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    verify(p.parse_args().out)
