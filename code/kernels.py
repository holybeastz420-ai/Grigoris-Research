"""Step 3. Deterministic designs, Jacobian checks, Monte Carlo and cusp tests."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from core import (CONFIG, SEEDS, check_disjoint, confidence, designs, lift, matrices,
                  membership, metrics, paired_lines, quadratic, rms, spectral_solve,
                  test_points, unit, write_rows)
from products import (analytic, cosines, factors, gram_parts, initialize,
                      predict, pullback, tangent_apply)

K = CONFIG["kernel"]
BASELINES = ("I", "S", "I_RF", "S_RF", "ReLU", "quadratic")


def design_trials():
    for d in K["dimensions"]:
        z = test_points(d)
        targets = matrices(d)
        for design, x in designs(d).items():
            check_disjoint(x, z)
            lines = paired_lines(x)
            r = np.linalg.matrix_rank(lift(lines)) if len(lines) else 0
            all_rank = np.linalg.matrix_rank(lift(x))
            xx = cosines(x, x)
            zx = cosines(z, x)
            for model in BASELINES:
                gram = analytic(xx, model)
                inv, rank, condition, mineig = spectral_solve(gram)
                cross = analytic(zx, model)
                for name, a in targets.items():
                    y, truth = quadratic(x, a), quadratic(z, a)
                    coeff = inv @ y
                    pred = cross @ coeff
                    train_error = rms(gram @ coeff - y)
                    distance = membership(lines, a)
                    expected = int(model == "S" and distance < 1e-10)
                    rank_claim = len(x) - len(lines) + r if model == "S" else len(x)
                    result = metrics(pred, truth)
                    # Unit-sphere ReLU baseline has degree one off the sphere.
                    degree = 1 if model == "ReLU" else 2
                    radius2 = rms(2**degree * pred - quadratic(2*z, a))
                    yield dict(d=d, design=design, target=name, model=model, n=len(x),
                               pairs=len(lines), paired_rank=r, all_rank=all_rank,
                               target_dimension=d*(d+1)//2, subspace_distance=distance,
                               gram_rank=rank, min_eigenvalue=mineig, condition=condition,
                               predicted_rank=rank_claim if model in ("I", "S") else "",
                               predicted_exact=expected if model in ("I", "S") else "",
                               observed_exact=int(result["max_abs"] <= 1e-8),
                               train=train_error, radius2=radius2, **result)


def boundary_trials():
    for d in [1] + K["dimensions"]:
        x = np.vstack((np.eye(d), -np.eye(d)))
        z = np.array([[2.], [-3.]]) if d == 1 else np.eye(d)[:2].sum(0)[None, :]/np.sqrt(2.)
        for sign in (-1., 1.):
            a = np.eye(d)
            if d > 1:
                a[0, 1] = a[1, 0] = .5*sign
            for model in ("I", "S", "quadratic"):
                gram = analytic(cosines(x, x), model)
                alpha = spectral_solve(gram)[0] @ quadratic(x, a)
                cross = analytic(cosines(unit(z), x), model)
                values = np.sum(z*z, axis=1) * (cross @ alpha)
                for index, (pred, true) in enumerate(zip(values, quadratic(z, a))):
                    yield dict(d=d, model=model, example=index, sign=sign,
                               min_target_eigenvalue=np.linalg.eigvalsh(a)[0],
                               max_train_label_difference_from_one=max(abs(quadratic(x, a)-1)),
                               prediction=pred, truth=true, abs_error=abs(pred-true))


def gradient_checks():
    """Independent central difference of each scalar parameter on non-kink inputs."""
    rng = np.random.default_rng(802)
    x = unit(rng.normal(size=(7, 3)))
    c = rng.normal(size=len(x))
    for model in ("I", "S"):
        params = initialize(model, 3, 8, 907)
        scale = 1/np.sqrt(8)
        eps = 1e-6
        mindist = min(np.min(np.abs(x @ w.T)) for w in params[1:])
        if mindist <= 2*eps:
            raise ValueError("Would cross a ReLU kink in central differences.")
        columns = []
        for block in params:
            for index in np.ndindex(block.shape):
                orig = block[index]
                block[index] = orig + eps
                right = predict(x, params, scale)
                block[index] = orig - eps
                left = predict(x, params, scale)
                block[index] = orig
                columns.append((right-left)/(2*eps))
        j = np.stack(columns, axis=1)
        direction = tuple(rng.normal(size=p.shape) for p in params)
        combine = lambda a: np.concatenate([v.ravel() for v in a])
        pb = pullback(x, factors(x, params), c, scale)
        jj = sum(gram_parts(x, x, params, scale))
        yield dict(model=model, parameters=j.shape[1], h=eps, min_kink_distance=mindist,
                   pullback_max=np.max(np.abs(combine(pb)-j.T @ c)),
                   tangent_max=np.max(np.abs(tangent_apply(x, params, scale, direction) -
                                             j @ combine(direction))),
                   gram_max=np.max(np.abs(jj - j @ j.T)),
                   radial_max=np.max(np.abs(predict(2.75*x, params, scale) -
                                            2.75**2 * predict(x, params, scale))))


def empirical_trials():
    for d in K["dimensions"]:
        # Includes 0, pi/2, pi and both signs of an oblique angle.
        x = np.vstack((np.eye(d)[:2], -np.eye(d)[:2],
                       unit(np.array([[1., 2.], [-2., 1.]]) @ np.eye(d)[:2])))
        t = cosines(x, x)
        for model in ("I", "S"):
            # Independent scaling is exactly the published sqrt(2/m).
            multiplier = 2. if model == "I" else 1.
            expected = multiplier * analytic(t, model)
            read = multiplier * analytic(t, model + "_RF")
            for m in K["jacobian_widths"]:
                for seed in SEEDS:
                    params = initialize(model, d, m, seed)
                    p, h = gram_parts(x, x, params, np.sqrt(multiplier/m))
                    est = p+h
                    yield dict(d=d, model=model, width=m, seed=seed,
                               scale_squared_times_width=multiplier,
                               relative=np.linalg.norm(est-expected)/np.linalg.norm(expected),
                               readout_relative=np.linalg.norm(p-read)/np.linalg.norm(read),
                               hidden_relative=np.linalg.norm(h-expected+read)/np.linalg.norm(expected-read),
                               diagonal=est[0, 0], orthogonal=est[0, 1], antipode=est[0, 2],
                               diagonal_ref=expected[0, 0], orthogonal_ref=expected[0, 1],
                               antipode_ref=expected[0, 2])


def empirical_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["d"], row["model"], row["width"])].append(row)
    for (d, model, width), group in groups.items():
        out = dict(d=d, model=model, width=width, seeds=len(group))
        for key in ("relative", "readout_relative", "hidden_relative",
                    "diagonal", "orthogonal", "antipode"):
            mean, low, high = confidence([r[key] for r in group])
            out.update({key: mean, key+"_lo": low, key+"_hi": high})
        yield out


def cusp_trials():
    for h in (.1, .03, .01, .003, .001):
        t = np.cos(h)
        i = (.75 - analytic(t, "I")) / h
        s = (analytic(t, "S") - (.5 + 3*t*t)) / h**3
        yield dict(h=h, independent=i, independent_ref=1/(2*np.pi),
                   independent_antipode=analytic(-t, "I") / h**4,
                   shared=s, shared_ref=2/(3*np.pi),
                   shared_antipode=analytic(-t, "S") / h**3,
                   even_identity_error=abs((analytic(t, "S")+analytic(-t, "S"))/2 -
                                           (.25+1.5*t*t)))


def run(out):
    write_rows(out/"derivatives.csv", gradient_checks())
    write_rows(out/"identification.csv", boundary_trials())
    write_rows(out/"designs.csv", design_trials())
    write_rows(out/"cusps.csv", cusp_trials())
    rows = list(empirical_trials())
    write_rows(out/"jacobians.csv", rows)
    write_rows(out/"jacobian_summary.csv", empirical_summary(rows))
