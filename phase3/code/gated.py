"""One untied gated block, train-centered intercept, manual backprop in float64."""
from typing import NamedTuple

import numpy as np
from scipy.special import expit


class Weights(NamedTuple):
    g: np.ndarray
    v: np.ndarray
    a: np.ndarray


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def init(seed, d, m, rho, readout_std=0.):
    # Independent streams keep row prefixes paired even when width changes.
    g = unit(np.random.default_rng([seed, 401]).normal(size=(m, d)))
    second = unit(np.random.default_rng([seed, 402]).normal(size=(m, d)))
    signs = np.random.default_rng([seed, 403]).choice([-1., 1.], size=(m, 1))
    if rho == "iid":
        v = second
    else:
        r = float(rho)
        z = unit(second - g * np.sum(g * second, axis=1, keepdims=True))
        v = signs * (r * g + np.sqrt(1 - r*r) * z)
    a = np.random.default_rng([seed, 404]).normal(scale=readout_std, size=m)
    return Weights(g, v, a)


def phi(s, gate):
    if gate == "bilinear":
        return s
    if gate == "reglu":
        return np.maximum(s, 0)
    if gate == "swiglu":
        return s * expit(s)
    raise ValueError(gate)


def features(x, w, gate):
    return phi(x @ w.g.T, gate) * (x @ w.v.T)


def feature_energy(h):
    return np.var(h, axis=0).mean()


def train_state(x, y, w, gate, gradients=True, frozen=False):
    """Train MSE, intercept, features and gradient of half the MSE."""
    scale = 1 / np.sqrt(len(w.a))
    s = x @ w.g.T
    t = x @ w.v.T
    if gate == "swiglu":
        sig = expit(s)
        p = s * sig
    else:
        p = phi(s, gate)
    h = p * t
    raw = (h @ w.a) * scale
    b = np.mean(y - raw)
    err = raw + b - y
    mse = err.dot(err) / len(x)
    if not gradients:
        return mse, b, h, None
    # Differentiating the fitted intercept subtracts mean(err), zero in exact arithmetic.
    r = (err - err.mean()) * (scale / len(x))
    da = h.T @ r
    if frozen:
        return mse, b, h, Weights(None, None, da)
    coeff = r[:, None] * w.a
    dv = (coeff * p).T @ x
    if gate == "reglu":
        coeff *= s > 0
    elif gate == "swiglu":
        coeff *= sig + p * (1 - sig)
    dg = (coeff * t).T @ x
    return mse, b, h, Weights(dg, dv, da)


def test_predictions(x, w, gate, intercept, paired):
    scale = 1 / np.sqrt(len(w.a))
    s = x @ w.g.T
    t = x @ w.v.T
    plus = (phi(s, gate) * t) @ w.a * scale + intercept
    if not paired:
        return plus, None
    minus = -(phi(-s, gate) * t) @ w.a * scale + intercept
    return plus, minus


def geometry(w, h):
    dot = unit(w.g) @ unit(w.v).T
    cos = np.diag(dot)
    mag = np.abs(cos)
    m = len(cos)
    null = (np.abs(dot).sum() - mag.sum()) / (m * (m-1))
    wt = np.abs(w.a) * h.std(axis=0)
    weighted = wt @ mag / wt.sum() if wt.sum() > 0 else np.nan
    return dict(align=mag.mean(), signed=cos.mean(), mismatch=null, excess=mag.mean()-null,
                weighted=weighted, mean_g=np.linalg.norm(w.g, axis=1).mean(),
                mean_v=np.linalg.norm(w.v, axis=1).mean(), norm_a=np.linalg.norm(w.a),
                feature_energy=feature_energy(h))


def gd(w, grad, lr):
    for param, derivative in zip(w, grad):
        if derivative is not None:
            param -= lr * derivative


class Adam:
    def __init__(self, w, lr, betas, eps):
        self.lr, self.betas, self.eps = lr, betas, eps
        self.u = [np.zeros_like(p) for p in w]
        self.v = [np.zeros_like(p) for p in w]
        self.k = 0

    def step(self, w, grad):
        b1, b2 = self.betas
        self.k += 1
        for param, derivative, u, v in zip(w, grad, self.u, self.v):
            u *= b1
            u += (1-b1) * derivative
            v *= b2
            v += (1-b2) * derivative**2
            param -= self.lr * (u / (1 - b1**self.k)) / (np.sqrt(v / (1 - b2**self.k)) + self.eps)
