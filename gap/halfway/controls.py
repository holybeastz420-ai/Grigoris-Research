"""Judge calibration, corruption audit and per-sample records."""
import numpy as np
import pandas as pd

from halfway.learn import data_for_guide
from halfway.measure import judge, libraries, match, stamp_info
from halfway.protocol import (ARMS, N, RESULTS, base, classifiers, data, draw_groups, draws,
                              render, stage)


def csv(frame, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    gz = dict(method="gzip", mtime=0) if path.suffix == ".gz" else None
    frame.to_csv(path, compression=gz, index=False, float_format="%.9g")


def displaced(task, x):
    """Put each full central stamp at the top left, preserving x for position."""
    y = np.full_like(x, -1)
    for sample, frame in zip(y, x, strict=True):
        c, _, stamp = stamp_info(frame)
        start = c if task == "position" else 0
        h, w = stamp.shape
        sample[:h, start:start+w] = stamp
    return y


def calibration_images(task):
    """Held-out nuisance and z. No trained model, no reverse process."""
    rng = np.random.default_rng(8675309)
    n = 256
    a, b = rng.random((2, n))
    c = render(task, rng.uniform(.35, .65, n), a, b)
    l = render(task, rng.uniform(0, .2, n), a, b)
    r = render(task, rng.uniform(.8, 1, n), a, b)
    cases = {"left": l, "right": r, "middle": c, "displaced": displaced(task, c),
             "black": -np.ones_like(c[:1]), "maximum": np.maximum(l, r), "blend": .5*(l+r)}
    if task == "orientation":
        forms = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                first = data.bar(8+dx, 5+dy, 9, 2.5, 0)
                second = data.bar(5+dx, 8+dy, 8, 2.5, np.pi/2)
                forms.append(2*data.down(np.maximum(first, second)*1.)-1)
        cases["elbow"] = np.array(forms, dtype="f4")
    return cases


def calibrate(task):
    cases = calibration_images(task)
    c = cases["middle"]
    strict, shift = libraries(task)
    for lib in (strict, shift):
        sub = c[:5]
        original = data.judge(sub, lib, .06)
        tiled = match(sub, lib)
        for x, y in zip(original, tiled, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-6)
    controls = []
    for label, x in cases.items():
        tab = judge(task, x).assign(task=task, test=label, sample=np.arange(len(x)))
        controls.append(tab)
    tab = pd.concat(controls)
    csv(tab, RESULTS/stage(task)/"calibration"/f"{task}.csv.gz")
    print("Calibration", task, "strict and translated templates", len(strict[0]), len(shift[0]))
    print(tab.groupby("test")[["strict", "shift", "wrong_count", "mixed_evidence"]]
          .mean().round(4).to_string(), flush=True)


def audit(method, task, seed):
    """Reconstruct each exact set of synthetic reject-class training images."""
    dest = base(method, task, seed)/"damaged.csv.gz"
    if dest.exists():
        return
    labels = np.array(["blank", "cut", "maximum", "fade"])
    rows = []
    for cid in classifiers(seed):
        clean, y, z, bad, kinds = data_for_guide(method, task, seed, cid)
        raw = bad.numpy()[:, 0]
        tab = judge(task, raw, detail=False)
        tab["cid"] = cid
        tab["index"] = np.arange(len(tab))
        tab["kind"] = labels[kinds.numpy()]
        tab["original_z"] = z
        tab["original_label"] = y.numpy()
        tab["unchanged"] = (bad == clean).flatten(1).all(1).numpy()
        if task == "intensity":
            # The disc has a full-brightness interior before intensity scaling.
            val = ((raw.max((1, 2))+1)/2-.25)/.75
            fade = kinds.numpy() == 3
            a = ((raw[fade].max((1, 2))+1)/2)/(.25+.75*z[fade])
            assert np.all((a >= .149999) & (a <= .650001))
            np.testing.assert_allclose((raw[fade]+1),
                                       (clean[fade, 0].numpy()+1)*a[:, None, None], atol=4.e-7)
            tab["analytic_z"] = np.where(fade, val, np.nan)
            tab["analytic_middle"] = fade & (val > .25) & (val < .75)
        rows.append(tab)
    csv(pd.concat(rows), dest)
    print("Damage audit", method, task, seed, "complete", flush=True)


def evaluate(method, task, seed):
    rows = []
    for arm in ARMS:
        for cid in draw_groups(method, seed, arm):
            x = draws(method, task, seed, arm, cid)
            row = judge(task, x).assign(method=method, task=task, seed=seed, arm=arm,
                                         cid=cid, sample=np.arange(N))
            # The strict metric has to agree with the unmodified uploaded call.
            z, err, valid = data.judge(x, libraries(task)[0], .06)
            np.testing.assert_array_equal(z, row.strict_z)
            np.testing.assert_array_equal(valid, row.strict_valid)
            np.testing.assert_allclose(err, row.strict_err, atol=1.e-6)
            rows.append(row)
    frame = pd.concat(rows)
    csv(frame, base(method, task, seed)/"scores.csv.gz")
    print(method, task, seed, frame.groupby("arm")[["strict", "shift"]].sum().to_dict(),
          flush=True)
