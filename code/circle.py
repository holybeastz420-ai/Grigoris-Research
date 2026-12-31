"""Independent numerical integration, Fourier alias predictions and grid baseline."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre

from core import (CONFIG, SEEDS, confidence, matrices, spectral_solve, write_rows)
from products import analytic

K = CONFIG["kernel"]
PI = np.pi
C = 1/(2*PI**2)


def eigen(j, model="I"):
    """Closed forms from the derivation. j is integral, possibly a vector."""
    j = np.abs(np.asarray(j, dtype=float))
    z = np.where((j == 0) | (j == 2), 3., j)**2
    if model == "I":
        main = C*(z*z + 2*z + 24)/(z*(z-4)**2)
        return np.where(j == 0, 1/8 + 9/(16*PI**2),
                        np.where(j == 2, 1/16 + 27/(128*PI**2), main))
    if model == "S":
        odd = 8*(z + 8)/(PI**2*z*(z-4)**2)
        return np.where(j == 0, 1., np.where(j == 2, 3/8, np.where(j % 2, odd, 0.)))
    raise ValueError(model)


def fourier_trials():
    for model in ("I", "S"):
        for j in range(21):
            value, err = quad(lambda h: analytic(np.cos(h), model)*np.cos(j*h)/PI,
                              0., PI, epsabs=1e-13, epsrel=1e-13, limit=200)
            exact = float(eigen(j, model))
            yield dict(model=model, frequency=j, integrand_estimate=value, quad_error=err,
                       predicted=exact, abs_error=abs(value-exact))


@lru_cache(maxsize=None)
def aliases(h, n):
    """Sum I harmonics h+rn, r nonzero. Remove the slow j^-2 part exactly."""
    r = np.arange(1, K["alias_cutoff"] + 1, dtype=float)
    j = h + n*np.r_[-r, r]
    lam = eigen(j)
    leading = PI**2/(3*n*n) if h == 0 else (PI/(n*np.sin(PI*h/n)))**2 - 1/h**2
    return C*leading + np.sum(lam - C/j**2), np.sum(lam**2)


def prediction(coeff, n):
    """coeff = (constant, cos 2t amplitude, sin 2t amplitude)."""
    a, b, c = coeff
    energy = np.array([a*a, .5*(b*b+c*c)])
    errors, projection, constants, lower = 0., 0., 0., 0.
    for h, power in zip((0, 2), energy):
        lam = eigen(h)
        extra, squared = aliases(h, n)
        errors += power*(extra**2 + squared)/(lam+extra)**2
        projection += power*squared/(lam**2 + squared)
        constants += power/(30*lam**2)
        q_h = abs(a) if h == 0 else np.hypot(b, c)/2
        lower = max(lower, q_h*min(.5, C/(200*lam))/n**2)
    return np.sqrt(errors), np.sqrt(projection), np.sqrt(constants), lower


def features(t):
    return np.column_stack((np.ones_like(t), np.cos(2*t), np.sin(2*t)))


def arc_quadrature(angles, split_antipodes=True):
    """Integrate with dt/(2 pi). Every singularity becomes an arc endpoint."""
    knots = angles % (2*PI)
    if split_antipodes:
        knots = np.r_[knots, (knots+PI) % (2*PI)]
    knots.sort()
    knots = knots[np.r_[True, np.diff(knots) > 1e-13]]
    if knots.size > 1 and knots[0]+2*PI-knots[-1] < 1e-13:
        knots = knots[:-1]
    half_gap = np.diff(np.r_[knots, knots[0]+2*PI])/2
    roots, weights = roots_legendre(K["quadrature_nodes"])
    t = knots[:, None] + half_gap[:, None]*(1 + roots)
    w = half_gap[:, None]*weights/(2*PI)
    return t.ravel(), w.ravel(), 2*half_gap.max()


def circle_gram(a, b, model):
    """Chunk evaluation keeps temporary arrays small on the largest integration grid."""
    out = np.empty((len(a), len(b)))
    for start in range(0, len(a), 512):
        out[start:start+512] = analytic(np.cos(a[start:start+512, None] - b), model)
    return out


def measured(nodes, coefficients, model, project, explicit):
    n = len(nodes)
    y = features(nodes) @ coefficients
    gram = circle_gram(nodes, nodes, model)
    alpha, rank, cond, minval = spectral_solve(gram, y, explicit=explicit)
    train = np.max(abs(gram @ alpha-y), axis=0)
    t, w, gap = arc_quadrature(nodes)
    truth = features(t) @ coefficients
    cross = circle_gram(t, nodes, model)
    def integrated(pred):
        return np.sqrt(w @ ((pred-truth)**2))
    error = integrated(cross @ alpha)
    best = [""]*len(error)
    if project:
        sw = np.sqrt(w)[:, None]
        coeff = np.linalg.lstsq(cross*sw, truth*sw, rcond=K["pinv_rtol"])[0]
        best = integrated(cross @ coeff)
    return dict(n=n, model=model, max_gap=gap, rank=rank, condition=cond,
                min_eigenvalue=minval), error, best, train


def circle_trials(explicit=False):
    a = matrices(2)["mixed"]
    targets = dict(constant=[1., 0., 0.], cosine=[0., 1., 0.], sine=[0., 0., 1.],
                   mixed=[np.trace(a)/2, (a[0, 0]-a[1, 1])/2, a[0, 1]])
    coeff = np.array(list(targets.values())).T
    for n in K["circle_sizes"]:
        nodes = np.arange(n)*2*PI/n
        for model in ("I", "S"):
            meta, errors, best, train = measured(nodes, coeff, model, model == "I" and n <= 128, explicit)
            for k, (name, c) in enumerate(targets.items()):
                pred, proj, const, lower = prediction(c, n) if model == "I" else ("",)*4
                yield dict(**meta, target=name, train_max=train[k], rmse=errors[k],
                           n2_rmse=n*n*errors[k], predicted=pred, constant=const,
                           lower=lower, measured_best=best[k], predicted_best=proj)


def irregular_trials(explicit=False):
    a = matrices(2)["mixed"]
    coeff = np.array([np.trace(a)/2, (a[0, 0]-a[1, 1])/2, a[0, 1]])
    for design in ("jitter", "uniform"):
        for n in K["irregular_sizes"]:
            for seed in SEEDS:
                rng = np.random.default_rng([seed, n, 700])
                u = rng.uniform(size=n)
                t = 2*PI*((np.arange(n)+.6*(u-.5))/n if design == "jitter" else u)
                meta, errors, _, train = measured(np.sort(t % (2*PI)), coeff[:, None], "I", False, explicit)
                yield dict(design=design, seed=seed, **meta, train_max=train[0],
                           rmse=errors[0], n2_rmse=errors[0]*n*n, lower=prediction(coeff, n)[3])


def irregular_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["design"], row["n"]].append(row)
    for (design, n), group in groups.items():
        mean, lo, hi = confidence([r["rmse"] for r in group])
        yield dict(design=design, n=n, rmse=mean, lo=lo, hi=hi, n2_rmse=n*n*mean,
                   max_condition=max(r["condition"] for r in group),
                   mean_largest_gap=np.mean([r["max_gap"] for r in group]))


def laplace_reference():
    """Wrapped Laplace spectrum of Beaglehole et al., Proposition 4.2.

    Sum exp(-M |t+2pi k|) over all integer wraps. The common scale cancels
    under interpolation. Integrate exact conditional expectation over noise.
    """
    n = 20
    nodes = 2*PI*np.arange(n)/n - PI
    t, w, _ = arc_quadrature(nodes, split_antipodes=False)
    truth = np.cos(t)
    for step in range(1, 101):
        m = float(step)
        def kernel(locs):
            dist = (locs[:, None] - nodes) % (2*PI)
            return np.exp(-m*dist) + np.exp(-m*(2*PI - dist))
        basis = kernel(t)
        weights = np.linalg.solve(kernel(nodes), basis.T).T
        bias = w @ (weights @ np.cos(nodes) - truth)**2
        variance = w @ np.sum(weights**2, axis=1)
        coeff = np.linalg.lstsq(basis*np.sqrt(w[:, None]), truth*np.sqrt(w), rcond=None)[0]
        approx = w @ (basis @ coeff - truth)**2
        yield dict(n=n, M=m, ratio=m/n, approximation=approx, noise_free_estimation=bias-approx,
                   noisy_estimation=variance, omitted_term_curve=approx+variance,
                   expected_mse=bias+variance)


def run(out):
    write_rows(out/"laplace_reference.csv", laplace_reference())
    write_rows(out/"fourier.csv", fourier_trials())
    for explicit, dest in [(True, out/"explicit_inverse"), (False, out)]:
        write_rows(dest/"circle.csv", circle_trials(explicit))
        rows = list(irregular_trials(explicit))
        write_rows(dest/"irregular.csv", rows)
        write_rows(dest/"irregular_summary.csv", irregular_summary(rows))
