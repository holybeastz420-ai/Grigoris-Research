"""Post hoc checks, separate from the prospectively specified contrasts."""
import numpy as np

from core import CONFIG, lift, quadratic, read_rows, rms, write_rows
from products import analytic, cosines, predict, scale_for
from training import C, data, population_map, run_trial, trials


def initialization_risk(fits):
    """Finite-test mean of the fixed-kernel expected squared residual at random start."""
    for d in C["dimensions"]:
        x, y, z, truth = data(d, False, False)
        half = len(z)//2
        for model in ("I", "S"):
            def cov(t):
                return analytic(t, model+"_RF") / analytic(1., model+"_RF")

            cxx, czx = cov(cosines(x, x)), cov(cosines(z, x))
            p = population_map(d, False, model)
            bias = p @ y - truth
            result = dict(d=d, model=model, centered_rmse=rms(bias))
            for key, sign in (("even", 1.), ("odd", -1.)):
                rows = (p[:half] + sign*p[half:])/2
                cross = (czx[:half] + sign*czx[half:])/2
                # Normalized covariance at one point = 1, at antipodes = 0.
                variance = .5 - 2*np.sum(rows*cross, axis=1) + np.sum((rows @ cxx)*rows, axis=1)
                if variance.min() < -1e-10:
                    raise ValueError("Negative residual variance")
                result[key+"_variance"] = float(np.mean(variance))
            direct = 1 - 2*np.sum(p*czx, axis=1) + np.sum((p @ cxx)*p, axis=1)
            result["min_raw_variance"] = direct.min()
            result["raw_theory"] = np.sqrt(np.mean(direct + bias*bias))
            for width in C["widths"]:
                subset = [r for r in fits if r["model"] == model and r["start"] == "ordinary"
                          and int(r["width"]) == width and int(r["d"]) == d
                          and r["condition"] == "main"]
                for key in ("raw", "pop_raw"):
                    result[f"{key}_{width}"] = rms([float(r[key]) for r in subset])
            yield result


def fit_diagnostics(fits):
    """Quartic projection floors and residuals predicted by slow population modes."""
    for d in C["dimensions"]:
        for condition in ("perturb", "quartic"):
            if d == 2 and condition == "quartic":
                continue
            x, y, _, _ = data(d, condition == "perturb", condition == "quartic")
            z = lift(x)
            floor = rms(z @ np.linalg.lstsq(z, y, rcond=None)[0] - y)
            for model in ("I", "S"):
                t = cosines(x, x)
                ref = analytic(t, model)
                vals, vectors = np.linalg.eigh(ref)
                rk = vals > vals[-1]*CONFIG["kernel"]["pinv_rtol"]
                cov = analytic(t, model+"_RF") / analytic(1., model+"_RF")
                eigen_energy = (vectors.T @ y)**2 + np.diag(vectors.T @ cov @ vectors)
                factors = (1.-C["gd_step_fraction"]*vals/vals[-1])**C["gd_steps"]
                expected = np.sqrt(np.mean(eigen_energy*factors**2))
                selected = [r for r in fits if r["condition"] == condition
                            and r["model"] == model and int(r["d"]) == d]
                yield dict(d=d, condition=condition, model=model, rank=int(sum(rk)), n=len(x),
                           gram_condition=vals[-1]/vals[rk][0],
                           quadratic_train_floor=floor, population_train_after_cap=expected,
                           actual_train_rms=rms([float(r["train"]) for r in selected]))


def local_jump(params, scale, model):
    """Choose the row with largest predicted jump, then evaluate the whole network.

    On either side of a single isolated gate along an affine line, the output
    is a quadratic. One-sided differences below are exact on those polynomials
    in real arithmetic. No smoothing or fitted derivative is used.
    """
    a, w, *more = params
    sizes = np.linalg.norm(w, axis=1)
    normals = w/sizes[:, None]
    if model == "I":
        v = more[0]
        orthogonal = v - normals*np.sum(normals*v, axis=1, keepdims=True)
        jump = .5*scale*a*sizes*np.linalg.norm(orthogonal, axis=1)
        j = int(np.argmax(abs(jump)))
        x = orthogonal[j] / np.linalg.norm(orthogonal[j])
        order = 1
    else:
        jump = 2.*scale*a*sizes**2
        j = int(np.argmax(abs(jump)))
        e = np.eye(w.shape[1])[np.argmin(abs(normals[j]))]
        x = e - (e @ normals[j])*normals[j]
        x /= np.linalg.norm(x)
        order = 2
    u = normals[j]
    others = np.delete(np.vstack(params[1:]), j, axis=0)
    location, slope = others @ x, others @ u
    clearance = np.min(abs(location)/np.maximum(abs(slope), 1e-100))
    h = min(.005, clearance/4)
    if h <= 1e-10 or np.any(abs(location) <= 2*h*abs(slope)):
        raise ValueError("A second gate is too close to isolate this row.")
    probes = x + np.arange(-2, 3)[:, None]*h*u
    values = predict(probes, params, scale)
    if model == "I":
        values = .5*(values + predict(-probes, params, scale))
        measured = (-6*values[2]+4*(values[1]+values[3])-values[0]-values[4])/(2*h)
    else:
        measured = (values[4]-2*values[3]+2*values[1]-values[0])/h**2
    return dict(row=j, order=order, gate_residual=abs(w[j] @ x), clearance=clearance, h=h,
                predicted=jump[j], measured=measured, relative_error=abs(measured/jump[j]-1))


def audit_weights(out):
    """Replay the ten primary fits exactly to retain final parameters and check kinks."""
    audit = []
    weights = {}
    with np.load(out/"fits_predictions.npz", allow_pickle=False) as predictions:
        for spec in trials():
            if (spec.condition, spec.start, spec.d, spec.width) != (
                    "main", "ordinary", C["primary_dimension"], C["control_width"]):
                continue
            row, _, prediction, params = run_trial(spec, return_params=True)
            error = np.max(abs(predictions[spec.identifier]-prediction))
            if error > 1e-10:
                raise ValueError("Primary replay did not agree")
            for key, value in zip(("a", "u", "v"), params):
                weights[spec.identifier+"_"+key] = value
            check = local_jump(params, scale_for(spec.model, spec.width), spec.model)
            audit.append(dict(run=row["run"], model=spec.model, seed=spec.seed,
                              max_replay_difference=error, **check))
    np.savez_compressed(out/"primary_weights.npz", **weights)
    write_rows(out/"local_jumps.csv", audit)


def run(out):
    fits = read_rows(out/"fits.csv")
    write_rows(out/"initialization_risk.csv", initialization_risk(fits))
    write_rows(out/"fit_diagnostics.csv", fit_diagnostics(fits))
    audit_weights(out)
