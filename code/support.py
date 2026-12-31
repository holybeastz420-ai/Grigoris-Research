"""CPU reconstruction of the broad-support and positive-quadrant comparison."""
from dataclasses import asdict, dataclass

import numpy as np

from core import CONFIG, SEEDS, circle, metrics, rms, test_points
from optim import Adam
from products import factors, initialize, predict, pullback, scale_for

C = CONFIG["support"]


@dataclass(frozen=True)
class SupportTrial:
    domain: str
    model: str
    seed: int

    @property
    def identifier(self):
        return f"support_{self.domain}_{self.model}_{self.seed}"


def trials():
    for seed in SEEDS:
        for domain in ("disk", "quadrant"):
            for model in ("I", "S", "MLP") if domain == "disk" else ("I", "S"):
                yield SupportTrial(domain, model, seed)


def disk_data(spec):
    rng = np.random.default_rng([spec.seed, 918])
    u, v = rng.random((2, C["n"]))
    limit = 2*np.pi if spec.domain == "disk" else np.pi/2
    x = np.sqrt(2.*u[:, None]) * circle(limit*v)
    return x, np.sum(x*x, axis=1)


def mlp_init(width, seed):
    a, u = initialize("S", 2, width, seed)
    v = np.random.default_rng([seed, 2, 4]).normal(size=(width, width))
    return a, u, v


def mlp_forward(x, params):
    a, u, v = params
    h = np.maximum(np.sqrt(2.) * (x @ u.T), 0.)
    k = np.maximum(np.sqrt(2./len(a)) * (h @ v.T), 0.)
    return (k @ a) / np.sqrt(len(a)), (h, k)


def mlp_pullback(x, params, saved, delta):
    a, _, v = params
    h, k = saved
    d = delta / np.sqrt(len(a))
    dk = (d[:, None] * a) * (k > 0.) * np.sqrt(2./len(a))
    dh = (dk @ v) * (h > 0.) * np.sqrt(2.)
    return d @ k, dh.T @ x, dk.T @ h


def check_mlp():
    """Central differences of every parameter on a small non-kink problem."""
    rng = np.random.default_rng(751)
    x, d = rng.normal(size=(7, 2)), rng.normal(size=7)
    params = mlp_init(6, 53)
    _, saved = mlp_forward(x, params)
    grads = mlp_pullback(x, params, saved, d)
    h = 1e-6
    discrepancy = 0.
    for block, deriv in zip(params, grads, strict=True):
        for index in np.ndindex(block.shape):
            old = block[index]
            block[index] = old+h
            right, plus = mlp_forward(x, params)
            block[index] = old-h
            left, minus = mlp_forward(x, params)
            block[index] = old
            if any(np.any((a > 0.) != (b > 0.)) for a, b in zip(plus, minus)):
                raise ValueError("Central difference crossed a kink")
            discrepancy = max(discrepancy, abs((right-left) @ d / (2*h) - deriv[index]))
    if discrepancy >= 1e-8:
        raise AssertionError(discrepancy)
    return discrepancy


def run_trial(spec):
    x, y = disk_data(spec)
    m = C["width"]
    simple = spec.model == "MLP"
    if simple:
        params = mlp_init(m, spec.seed)
    else:
        params = initialize(spec.model, 2, m, spec.seed)
        scale = scale_for(spec.model, m)

    def evaluate(inputs):
        if not simple:
            return predict(inputs, params, scale)
        return np.concatenate([mlp_forward(inputs[i:i+256], params)[0]
                               for i in range(0, len(inputs), 256)])

    shuffle = np.random.default_rng([spec.seed, 919])
    optim = Adam(params)
    trace = []
    initial_error = rms(evaluate(x) - y)
    trace.append(dict(run=spec.identifier, epoch=0, train=initial_error))
    for epoch in range(1, C["epochs"]+1):
        order = shuffle.permutation(len(x))
        for j in range(0, len(x), C["batch"]):
            inds = order[j:j+C["batch"]]
            b, labels = x[inds], y[inds]
            if simple:
                values, cache = mlp_forward(b, params)
                grad = mlp_pullback(b, params, cache, 2*(values-labels)/len(inds))
            else:
                cache = factors(b, params)
                values = scale * (cache[0] @ params[0])
                grad = pullback(b, cache, 2*(values-labels)/len(inds), scale)
            optim.update(params, grad, C["adam_step"])
        if epoch in (1, 5, 10, 20, 30, 40, C["epochs"]):
            trace.append(dict(run=spec.identifier, epoch=epoch, train=rms(evaluate(x) - y)))
    z = test_points(2)
    positive = (z[:, 0] > 0) & (z[:, 1] > 0)
    y_unit = np.ones(len(z))
    out = dict(run=spec.identifier, **asdict(spec), width=m, n=len(x),
               parameters=sum(p.size for p in params), updates=optim.step_number,
               initial_train=initial_error, train=trace[-1]["train"])
    values = []
    for radius in C["test_radii"]:
        pred = evaluate(z*radius)
        values.append(pred)
        rel = pred/radius**2
        part = metrics(rel, y_unit)
        for key in ("raw", "even", "odd"):
            out[f"r{radius:g}_{key}"] = part[key]
        out[f"r{radius:g}_inside"] = rms(rel[positive]-1.)
        out[f"r{radius:g}_outside"] = rms(rel[~positive]-1.)
    return out, trace, np.stack(values)
