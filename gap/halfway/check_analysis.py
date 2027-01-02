"""Unit checks of diagnostics, grouping and calibration on fabricated tensors."""
from contextlib import redirect_stdout
from io import StringIO
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from halfway import fit_forecast as ff, tables, ties
from halfway.protocol import ARMS, CACHE, DEV, N, SEEDS


def check_ties():
    class Fixed:
        def __init__(self, sign):
            self.sign = sign

        def __call__(self, x, t):
            return torch.tensor([[self.sign*10., 0., 2.]]).expand(len(t), -1)

    dummy = torch.zeros(N, 1, 16, 16)
    noise = dummy.repeat(ties.REPLICATES, 1, 1, 1)
    heads = [Fixed(1), Fixed(-1)]
    extremes = ties.assess(dummy, noise, heads, None, "binary")
    assert extremes.deviation.min() > .49 and not extremes.near.any()
    assert extremes.fifth.sum() == 24 and extremes.fifth.iloc[:24].all()
    equal = ties.assess(dummy, noise, [Fixed(0)], None, "reject")
    assert equal.near.all() and (equal.rejection > .75).all()
    np.testing.assert_allclose(equal.balance, -np.log(4), rtol=1.e-6)
    np.testing.assert_allclose(equal.reward-equal.balance, 2*np.log1p(-equal.rejection), atol=1.e-6)
    extremes = extremes.assign(method="pilot", task="dummy", hit=False)
    tab = ties.aggregate(extremes, ["hit"], ["method", "task"]).set_index("set")
    assert tab.loc["near", "n"] == 0 and tab.loc["fifth", "n"] == 24


def check_calibration():
    x = np.arange(6, dtype=float)
    y = x/5
    np.testing.assert_allclose(ff.cv(x, y), y, atol=1e-12)
    np.testing.assert_allclose(ff.cv(-x, y), (y.sum()-y)/5, atol=1e-12)
    np.testing.assert_allclose(ff.cv(x*0, y), (y.sum()-y)/5, atol=1e-12)
    assert ff.forecast(12., ff.line(x, y)) == 1
    assert ff.forecast(-12., ff.line(x, y)) == 0

    rows, cov = [], []
    for i, task in enumerate(DEV):
        for arm in ARMS:
            for seed in SEEDS:
                for j in range(5):
                    row = dict(method="pilot", task=task, seed=seed, cid=-1, arm=arm)
                    rows.append(dict(**row, **{m: j < i for m in tables.METRICS}))
            if arm != "unguided":
                cov.append(dict(method="pilot", arm=arm, task=task, response=1-i/5,
                                direct=i/5, geometry=i/10, prior=-.5))
    prev = ff.RESULTS
    with TemporaryDirectory(dir=CACHE) as folder:
        try:
            import json
            ff.RESULTS = Path(folder)
            out = ff.RESULTS/"dev"
            tables.comparisons(pd.DataFrame(rows), out)
            pd.DataFrame(cov).to_csv(out/"diagnostics.csv", index=False)
            with redirect_stdout(StringIO()):
                ff.calibrate()
            result = json.loads((out/"calibration.json").read_text())
            assert result["selected"] == "direct"
            assert result["fits"]["binary_strict"]["response"]["slope"] == 0
            assert abs(result["fits"]["binary_strict"]["direct"]["slope"]-1.) < 1e-12
        finally:
            ff.RESULTS = prev


if __name__ == "__main__":
    check_ties()
    check_calibration()
    print("Synthetic diagnostic and grouping checks passed")
