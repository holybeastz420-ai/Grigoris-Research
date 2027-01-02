"""Six-attribute calibration only. Features are frozen before reverse sampling."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from halfway.batch import tasks
from halfway.forecast import FEATURES, LEVELS, NPROBE
from halfway.protocol import ARMS, DEV, RESULTS, SEEDS, base, draw_groups

FAMILIES = ("constant",) + FEATURES
JUDGES = ("strict", "shift")
CANDIDATES = ("response", "direct")
KEYS = ["method", "task", "arm"]


def directions(stage, *, require_clean=False):
    pieces = []
    for method, task in tasks(stage):
        for seed in SEEDS:
            folder = base(method, task, seed)
            if require_clean and list(folder.glob("*.npz")):
                raise RuntimeError("Found pre-existing generated samples")
            tab = pd.read_csv(folder/"directions.csv.gz")
            assert tab.method.eq(method).all() and tab.task.eq(task).all() and tab.seed.eq(seed).all()
            assert np.isfinite(tab.select_dtypes("number")).all().all()
            assert set(tab["index"]) == set(range(NPROBE))
            assert set(tab.arm) == set(ARMS[1:])
            assert set(tab.side) == {0, 1} and set(tab.sigma) == set(LEVELS)
            assert not tab.duplicated(["arm", "cid", "side", "sigma", "index"]).any()
            assert tab.groupby(["arm", "cid", "side", "sigma"]).size().eq(NPROBE).all()
            assert tab[list(FEATURES)].abs().max().max() <= 1.00000001
            for arm, g in tab.groupby("arm"):
                ids = draw_groups(method, seed, arm)
                assert set(g.cid) == set(ids)
                assert len(g) == 2*NPROBE*len(LEVELS)*len(ids)
            pieces.append(tab)
    raw = pd.concat(pieces, ignore_index=True)
    rows = raw.assign(zero_g=raw.g_norm.eq(0), zero_sensitivity=raw.sensitivity.eq(0),
                      zero_physical=raw.tangent_norm.eq(0))
    by = rows.groupby(KEYS+["seed", "cid", "side", "sigma"], as_index=False)[
        list(FEATURES)+["zero_g", "zero_sensitivity", "zero_physical", "reward"]].mean()
    features = by.groupby(KEYS, as_index=False)[list(FEATURES)].mean()
    assert np.isfinite(features[list(FEATURES)]).all().all()
    return by, features


def write_measurements(stage):
    out = RESULTS/stage
    files = [out/"diagnostic_detail.csv", out/"diagnostics.csv"]
    fresh = not all(path.is_file() for path in files)
    breakdown, x = directions(stage, require_clean=fresh)
    for tab, path in zip((breakdown, x), files, strict=True):
        body = tab.to_csv(index=False, float_format="%.12g")
        # Allow read-only verification of an already-complete measurement.
        if path.exists():
            if path.read_text() != body:
                raise ValueError(f"Forward measurements changed: {path}")
        else:
            path.write_text(body)
    print(x[x.arm == "binary"].round(3).to_string(index=False))


def line(x, y):
    a, b = np.mean(x), np.mean(y)
    var = np.sum((x-a)**2)
    slope = max(0., float(np.dot(x-a, y-b)/var)) if var > 1.e-18 else 0.
    return {"constant": float(b-slope*a), "slope": slope}


def forecast(x, coeff):
    return np.clip(coeff["constant"]+coeff["slope"]*x, 0., 1.)


def cv(x, y):
    preds = []
    for i in range(len(y)):
        use = np.arange(len(y)) != i
        preds.append(forecast(x[i], line(x[use], y[use])))
    return np.asarray(preds)


def estimate(features, values):
    assert np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1
    result = {}
    for kind in FAMILIES:
        x = np.zeros(len(values)) if kind == "constant" else features[kind].to_numpy()
        estimates = cv(x, values)
        result[kind] = dict(**line(x, values), cv_mae=float(np.abs(estimates-values).mean()),
                            rho=None if np.ptp(x) == 0 or np.ptp(values) == 0 else
                            float(spearmanr(x, values).statistic), loo=estimates.tolist())
    return result


def calibrate():
    dev = RESULTS/"dev"
    features = pd.read_csv(dev/"diagnostics.csv")
    features = features[features.method == "pilot"].set_index(["arm", "task"]).sort_index()
    rates = pd.read_csv(dev/"rates.csv")
    rates = rates[rates.method == "pilot"].set_index(["metric", "arm", "task"]).sort_index()
    models = {}
    report = []
    for arm in ARMS[1:]:
        for judge in JUDGES:
            x = features.loc[arm].loc[list(DEV)]
            y = rates.loc[(judge, arm), "mean"].loc[list(DEV)].to_numpy()/100
            results = estimate(x, y)
            models[f"{arm}_{judge}"] = results
            for k, values in results.items():
                for name, v, pred in zip(DEV, y, values["loo"], strict=True):
                    report.append(dict(arm=arm, metric=judge, model=k, left_out=name,
                                       actual=v, predicted=pred, error=abs(v-pred)))
    primary = models["binary_strict"]
    # Both slopes and performance comparisons are on fractions.
    chosen = min(CANDIDATES, key=lambda k: primary[k]["cv_mae"])
    obj = dict(criterion="binary_strict", selected=chosen, order=list(DEV), fits=models)
    (dev/"calibration.json").write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    table = pd.DataFrame(report)
    table.to_csv(dev/"leave_one_out.csv", index=False)
    print(table.groupby(["arm", "metric", "model"]).error.mean().unstack().round(3))
    print("Selected", chosen, "for all guides and judges")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["measure", "fit"])
    p.add_argument("--stage", choices=["dev", "holdout"], default="dev")
    a = p.parse_args()
    if a.action == "measure":
        write_measurements(a.stage)
    else:
        assert a.stage == "dev"
        calibrate()
