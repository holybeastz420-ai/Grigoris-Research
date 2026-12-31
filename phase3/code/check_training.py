"""Preflight checks. A tiny independent scalar objective validates every derivative."""
import math

import numpy as np

from data import CFG, data
from gated import (Adam, Weights, features, gd, geometry, init, test_predictions,
                   train_state, unit)
from train import jobs


def objective(x, y, w, gate):
    vals = []
    for sample in x:
        total = 0.
        for g, v, a in zip(*w):
            s = sample.dot(g)
            p = {"bilinear": s, "reglu": max(s, 0), "swiglu": s / (1 + math.exp(-s))}[gate]
            total += a * p * sample.dot(v)
        vals.append(total / math.sqrt(len(w.a)))
    return np.var(np.array(vals) - y) / 2


def preflight():
    rng = np.random.default_rng(1900)
    d, m = 5, 7
    x, y = rng.normal(size=(15, d)), rng.normal(size=15)
    assert len(list(jobs())) == len(set(jobs())) == 1020
    for rho in CFG["starts"]:
        w = init(224, d, m, rho, .3)
        np.testing.assert_allclose(np.linalg.norm(w.g, axis=1), 1.)
        np.testing.assert_allclose(np.linalg.norm(w.v, axis=1), 1.)
        if rho != "iid":
            np.testing.assert_allclose(abs((w.g * w.v).sum(axis=1)), float(rho), atol=1e-14)
    for gate in CFG["gates"]:
        w = init(224, d, m, ".4", .3)
        assert abs(x @ w.g.T).min() > 1e-5
        mse, b, h, grad = train_state(x, y, w, gate)
        assert abs(mse / 2 - objective(x, y, w, gate)) < 1e-12
        err = []
        for param, deriv in zip(w, grad):
            for idx in np.ndindex(param.shape):
                old = param[idx]
                step = 1e-6
                param[idx] = old + step
                plus = objective(x, y, w, gate)
                param[idx] = old - step
                minus = objective(x, y, w, gate)
                param[idx] = old
                err.append(abs((plus - minus) / (2*step) - deriv[idx]))
        assert max(err) < 5e-8
        print(gate, len(err), "gradient entries, max abs error", format(max(err), ".3e"))
        pred, rev = test_predictions(x, w, gate, b, True)
        np.testing.assert_allclose(pred.mean(), y.mean(), atol=1e-14)
        np.testing.assert_allclose(pred, h @ w.a / np.sqrt(m) + b)
        coef = 1. if gate == "bilinear" else .5
        quad = ((x @ w.g.T) * (x @ w.v.T)) @ w.a / np.sqrt(m)
        np.testing.assert_allclose((pred + rev)/2, b + coef*quad, atol=1e-14)
        # Value rescaling has exact function symmetry. Only sign flips have
        # general trajectory symmetry for the Euclidean updates used here.
        signs = (-1.)**np.arange(m)
        scale = signs * np.geomspace(.25, 4., m)
        w2 = Weights(w.g, w.v * scale[:, None], w.a / scale)
        h2 = features(x, w2, gate)
        np.testing.assert_allclose(h @ w.a, h2 @ w2.a, atol=1e-14)
        for k in ["align", "weighted", "mismatch"]:
            np.testing.assert_allclose(geometry(w, h)[k], geometry(w2, h2)[k], atol=1e-14)
        for optimizer in ["gd", "adam"]:
            u = init(225, d, m, "1", .3)
            v = Weights(u.g.copy(), u.v * signs[:, None], u.a * signs)
            opt = [Adam(par, .003, CFG["betas"], CFG["epsilon"]) for par in [u, v]]
            for _ in range(5):
                for w0, alg in zip([u, v], opt):
                    deriv = train_state(x, y, w0, gate)[-1]
                    if optimizer == "adam":
                        alg.step(w0, deriv)
                    else:
                        gd(w0, deriv, .18)
                np.testing.assert_allclose(u.g, v.g, atol=1e-14)
                np.testing.assert_allclose(u.v, signs[:, None]*v.v, atol=1e-14)
                np.testing.assert_allclose(u.a, signs*v.a, atol=1e-14)
            alignment = np.abs((unit(u.g)*unit(u.v)).sum(axis=1))
            if gate != "swiglu":
                np.testing.assert_allclose(alignment, 1., atol=1e-14, rtol=0)
            else:
                assert min(alignment) < 1 - 1e-10
    for seed in CFG["seeds"]:
        for task in CFG["tasks"]:
            ds = data(task, seed)
            assert not np.shares_memory(ds.x, ds.xt)
            assert all(np.isfinite(z).all() for z in (ds.x, ds.y, ds.xt, ds.yt))
            if task != "digits":
                np.testing.assert_array_equal(ds.even + ds.odd, ds.yt)
                assert len(ds.y) == 128 and len(ds.yt) == 4096
            else:
                assert len(ds.y) == 384 and len(ds.yt) == 1413 and len(np.unique(ds.split)) == 1797
                np.testing.assert_allclose(np.linalg.norm(ds.x, axis=1), 4.)
    print("Preflight passed")


if __name__ == "__main__":
    preflight()
