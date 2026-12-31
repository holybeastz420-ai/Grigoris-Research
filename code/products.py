"""Bias-free ReLU products. I uses two matrices, S reuses one matrix twice.

Parameters are a tuple (readout, first projection[, second projection]).
Jacobians are factored by neuron to avoid a giant [samples, parameters] array.
"""
from __future__ import annotations

import numpy as np

from core import paired


def moments(cosine):
    t = np.clip(cosine, -1., 1.)
    b = np.pi - np.arccos(t)
    s = np.sqrt(np.maximum((1. - t) * (1. + t), 0.))
    g = b / (2*np.pi)
    c = (s + b*t) / (2*np.pi)
    h = (b*(1. + 2*t*t) + 3*s*t) / (2*np.pi)
    return g, c, h


def analytic(t, model):
    """Raw population kernels on the unit sphere. RF means readout only."""
    g, c, h = moments(t)
    if model == "I":
        return c*c + 2*t*g*c
    if model == "S":
        return h + 4*t*c
    if model == "I_RF":
        return c*c
    if model == "S_RF":
        return h
    if model == "ReLU":
        return 2*(c + t*g)
    if model == "quadratic":
        return t*t
    raise ValueError(model)


def cosines(x, z):
    """Unit rows. Snap roundoff at exactly coincident and opposite directions."""
    t = np.clip(x @ z.T, -1., 1.)
    near = np.abs(t) > 1. - 8*np.finfo(float).eps
    t[near] = np.sign(t[near])
    return t


def initialize(model, d, m, seed, rho=0., mirror=False):
    """Separate streams make the common parameters identical across comparisons."""
    if mirror and m % 2:
        raise ValueError("Mirrored rows require even width")
    n = m//2 if mirror else m
    streams = [np.random.default_rng([seed, d, i]) for i in (1, 2, 3)]
    a = streams[0].standard_normal(n)
    u = streams[1].standard_normal((n, d))
    w = [u]
    if model == "I":
        v = streams[2].standard_normal((n, d))
        w.append(rho*u + np.sqrt(1.-rho*rho)*v)
    elif model != "S":
        raise ValueError(model)
    if mirror:
        return (np.tile(a, 2), *(paired(block) for block in w))
    return (a, *w)


def scale_for(model, m, rho=0.):
    """Ordinary and centered training use unit initial variance before centering."""
    return 1. / np.sqrt(m * moments(1. if model == "S" else rho)[2])


def factors(x, params):
    """Value and scalar derivative factors before multiplying by output scale."""
    a, u, *more = params
    ru = np.maximum(x @ u.T, 0.)
    if not more:
        return ru*ru, 2.*ru*a
    rv = np.maximum(x @ more[0].T, 0.)
    return ru*rv, (ru > 0.)*rv*a, (rv > 0.)*ru*a


def predict(x, params, scale, batch=256):
    out = np.empty(len(x))
    a, u, *more = params
    for start in range(0, len(x), batch):
        z = x[start:start+batch]
        ru = np.maximum(z @ u.T, 0.)
        rv = np.maximum(z @ more[0].T, 0.) if more else ru
        out[start:start+batch] = scale * ((ru*rv) @ a)
    return out


def pullback(x, f, delta, scale):
    """Apply the transposed parameter Jacobian to an arbitrary output derivative."""
    phi, *hidden = f
    weighted = scale*delta
    return (weighted @ phi, *((weighted[:, None] * h).T @ x for h in hidden))


def gram_parts(x, z, params, scale):
    """Empirical NTK contributions, readout then all hidden blocks."""
    f = factors(x, params)
    g = f if x is z else factors(z, params)
    readout = f[0] @ g[0].T
    hidden = sum(left @ right.T for left, right in zip(f[1:], g[1:])) * (x @ z.T)
    return readout * scale**2, hidden * scale**2


def gram(x, params, scale, hidden_rate=1.):
    readout, hidden = gram_parts(x, x, params, scale)
    return readout + hidden_rate * hidden


def tangent_apply(x, params, scale, displacement, batch=256):
    """Evaluate J(x) times a parameter displacement without forming J explicitly."""
    out = np.empty(len(x))
    da, *dw = displacement
    for start in range(0, len(x), batch):
        z = x[start:start+batch]
        phi, *hidden = factors(z, params)
        out[start:start+batch] = scale * (phi @ da + sum(
            np.sum(h * (z @ step.T), axis=1) for h, step in zip(hidden, dw)))
    return out
