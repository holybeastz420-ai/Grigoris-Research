"""Fully nonlinear finite-width experiments, one trial per model and seed."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from core import (CONFIG, SEEDS, check_disjoint, designs, lift, metrics, paired_lines, quadratic,
                  rms, spectral_solve, target, test_points, unit)
from optim import Adam, descent
from products import (analytic, cosines, factors, gram, initialize, moments, predict, pullback,
                      scale_for, tangent_apply)

C = CONFIG["training"]
TRACE = (0, 1, 5, 10, 25, 50, 100, 200, 500, 1000, 2000, 4000, 6000, 8000, 10000)


@dataclass(frozen=True)
class Trial:
    condition: str
    start: str
    d: int
    width: int
    model: str
    seed: int

    @property
    def rho(self):
        if self.model == "S" or self.condition == "equal":
            return 1.
        return .9 if self.condition == "near" else 0.

    @property
    def hidden_rate(self):
        return .5 if self.condition == "half" else 1.

    @property
    def identifier(self):
        return "_".join(str(v) for v in asdict(self).values())


def trials():
    m0 = C["control_width"]
    for d in C["dimensions"]:
        for width in C["widths"]:
            for start in ("ordinary", "centered"):
                for seed in SEEDS:
                    for model in ("I", "S"):
                        yield Trial("main", start, d, width, model, seed)
        for condition in ("mirror", "perturb", "adam", "quartic", "budget", "near", "equal", "half"):
            if condition == "quartic" and d == 2:
                continue
            models = {"budget": "S", "near": "I", "equal": "I", "half": "S"}.get(condition, "IS")
            m = round(m0*(2*d+1)/(d+1)) if condition == "budget" else m0
            for seed in SEEDS:
                for model in models:
                    yield Trial(condition, "ordinary", d, m, model, seed)


@lru_cache(maxsize=12)
def data(d, perturbed, quartic):
    x = designs(d)["balanced"]
    z = test_points(d)
    if perturbed:
        # Deterministic design change, shared by every seed and architecture.
        mask = x[len(x)//2:]
        v = np.random.default_rng([d, 881]).standard_normal(mask.shape)
        tangent = unit(v - mask * np.sum(v*mask, axis=1, keepdims=True))
        h = C["perturbation_radians"]
        mask[:] = np.cos(h)*mask + np.sin(h)*tangent
        if len(paired_lines(x)):
            raise ValueError("The perturbation left an unintended pair.")
    check_disjoint(x, z)
    name = "quartic" if quartic else "mixed"
    return x, target(x, name), z, target(z, name)


def optimize(spec, params, scale, x, y, offset, initial_gram):
    """The evaluation data never enter the training or stopping loop."""
    adam = spec.condition == "adam"
    if adam:
        optimizer = Adam(params)
        steps = C["adam_steps"]
        lr = C["adam_step_numerator"] / np.sqrt(spec.width)
    else:
        steps = C["gd_steps"]
        lr = C["gd_step_fraction"] / np.linalg.eigvalsh(initial_gram)[-1]
    history = []
    for j in range(steps+1):
        f = factors(x, params)
        residual = scale * (f[0] @ params[0]) - offset - y
        error = rms(residual)
        broken = not np.isfinite(error)
        stop = broken or error <= C["train_stop_rms"] or j == steps
        if j in TRACE or stop:
            history.append(dict(run=spec.identifier, step=j, train=error))
        if stop:
            status = "nonfinite" if broken else "tolerance" if error <= C["train_stop_rms"] else "cap"
            return history, status, lr
        if adam:
            grad = pullback(x, f, residual/len(x), scale)
            rate = lr*(1.+np.cos(np.pi*j/(steps-1)))/2
            optimizer.update(params, grad, rate)
        else:
            grad = pullback(x, f, residual, scale)
            descent(params, grad, lr, spec.hidden_rate)
        del f, grad  # avoid keeping the previous Jacobian active during the next evaluation
    raise RuntimeError("Failed to stop")


def linear_prediction(spec, x, y, z, initial, scale, initial_gram, fx, fz):
    """Converged, unregularized empirical tangent fit, retaining the initial function."""
    weights, rank, condition, _ = spectral_solve(initial_gram, y-fx)
    dtheta = pullback(x, factors(x, initial), weights, scale)
    step = (dtheta[0], *(spec.hidden_rate*b for b in dtheta[1:]))
    prediction = fz + tangent_apply(z, initial, scale, step)
    train = rms(fx + initial_gram @ weights - y)
    return prediction, rank, condition, train


@lru_cache(maxsize=20)
def population_map(d, perturbed, kind):
    x, _, z, _ = data(d, perturbed, False)

    def kernel(t):
        if kind == "equal":
            _, c, h = moments(t)
            return h + 2*t*c
        return analytic(t, kind)

    g = kernel(cosines(x, x))
    kz = kernel(cosines(z, x))
    # Factor once, retaining only positive modes. Population scales cancel.
    return spectral_solve(g, kz.T)[0].T


def even_matrix(params, scale):
    a, w = params
    return (.5*scale) * (w.T @ (w*a[:, None]))


def run_trial(spec, *, return_params=False):
    x, y, z, truth = data(spec.d, spec.condition == "perturb", spec.condition == "quartic")
    initial = initialize(spec.model, spec.d, spec.width, spec.seed, spec.rho,
                         mirror=spec.condition == "mirror")
    params = tuple(p.copy() for p in initial)
    scale = scale_for(spec.model, spec.width, spec.rho)
    centered = spec.start == "centered"
    out_x = predict(x, initial, scale)
    fx = np.zeros_like(y) if centered else out_x
    offset = out_x if centered else np.zeros_like(y)
    g0 = gram(x, initial, scale, spec.hidden_rate)
    history, status, lr = optimize(spec, params, scale, x, y, offset, g0)
    # No test metrics above this point.
    out_z = predict(z, initial, scale)
    fz = np.zeros_like(truth) if centered else out_z
    pred = predict(z, params, scale) - (out_z if centered else 0.)
    train = rms(predict(x, params, scale)-offset-y)
    diag = metrics(pred, truth)
    g1 = gram(x, params, scale, spec.hidden_rate)
    delta = np.sqrt(sum(np.sum((p-q)**2) for p, q in zip(params, initial)))
    theta0 = np.sqrt(sum(np.sum(p*p) for p in initial))
    tangent, rank, condition, tan_train = linear_prediction(
        spec, x, y, z, initial, scale, g0, fx, fz)
    ref = metrics(tangent, truth)

    # No simple population formula from step 1 for rho=0.9.
    pop = dict(pop_raw="", pop_even="", pop_odd="", distance_pop="")
    if spec.condition != "near":
        kind = "equal" if spec.condition in ("equal", "half") else spec.model
        p = fz + population_map(spec.d, spec.condition == "perturb", kind) @ (y-fx)
        pp = metrics(p, truth)
        pop.update(pop_raw=pp["raw"], pop_even=pp["even"], pop_odd=pp["odd"],
                   distance_pop=rms(pred-p))

    matrix_error = bound = ""
    if spec.model == "S":
        a = even_matrix(params, scale)
        if centered:
            a -= even_matrix(initial, scale)
        left, right = np.split(pred, 2)
        matrix_error = np.max(abs(.5*(left+right)-quadratic(z[:len(left)], a)))
        if spec.condition not in ("perturb", "quartic"):
            lines = paired_lines(x)
            smin = np.linalg.svd(lift(lines), compute_uv=False)[-1]
            bound = np.sqrt(len(lines))*train/smin
    row = dict(run=spec.identifier, **asdict(spec), n=len(x), parameters=sum(p.size for p in params),
               rho=spec.rho, optimizer="Adam" if spec.condition == "adam" else "GD",
               hidden_rate=spec.hidden_rate, scale=scale, step_size=lr, steps=history[-1]["step"],
               status=status, train=train, fit=int(train <= C["train_fit_rms"]),
               **diag, matrix_error=matrix_error, even_bound=bound,
               initial_rms=rms(fz), parameter_change=delta/theta0,
               gram_change=np.linalg.norm(g1-g0)/np.linalg.norm(g0),
               tangent_rank=rank, tangent_condition=condition, tangent_train=tan_train,
               tangent_raw=ref["raw"], tangent_even=ref["even"], tangent_odd=ref["odd"],
               distance_tangent=rms(pred-tangent), **pop)
    if return_params:
        return row, history, pred, params
    return row, history, pred
