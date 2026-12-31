"""Fail loudly on missing data, arithmetic errors and missed deterministic predictions.

Statistical decisions are reported as outcomes and never used to select runs.
"""
import numpy as np

from core import CONFIG, SEEDS, read_rows


def require(ok, what):
    if not ok:
        raise AssertionError(what)


def numbers(rows, field):
    return np.array([float(r[field]) for r in rows])


def laplace_check(rows):
    """Independent of the Gram solve. Between samples the interpolant solves f''=M²f.

    Only endpoint values enter via two sinh weights. Averaging over the 20 equally
    spaced phases eliminates the phase and leaves a one-gap integral.
    """
    from scipy.integrate import quad
    require(len(rows) == 100, "Laplace grid incomplete")
    length = 2*np.pi/20
    differences = []
    for row in rows:
        m = float(row["M"])

        def mse(u):
            x = length*u
            a, b = np.sinh(m*(length-x))/np.sinh(m*length), np.sinh(m*x)/np.sinh(m*length)
            bias = .5*abs(a + b*np.exp(1j*length) - np.exp(1j*x))**2
            return bias + a*a + b*b

        ref = quad(mse, 0., 1., epsabs=1e-13, epsrel=1e-13)[0]
        differences.append(abs(ref - float(row["expected_mse"])))
    require(max(differences) < 1e-10, "Laplace integral")
    return max(differences)


def verify_kernel(out):
    k = CONFIG["kernel"]
    design = read_rows(out/"designs.csv")
    require(len(design) == 4*7*3*6, "missing design trials")
    claims = [r for r in design if r["model"] in ("I", "S")]
    require(all(r["gram_rank"] == r["predicted_rank"] for r in claims), "Gram rank")
    require(all(r["observed_exact"] == r["predicted_exact"] for r in claims), "exactness")
    require(max(numbers(claims, "train")) < 1e-8, "fit residual")
    require(max(numbers(design, "split_error")) < 1e-9, "parity decomposition")
    require(all(r["observed_exact"] == "1" for r in design
                if r["model"] == "quadratic" and r["all_rank"] == r["target_dimension"]),
            "explicit quadratic baseline")
    boundary = read_rows(out/"identification.csv")
    require(len(boundary) == 36 and all(float(r["max_train_label_difference_from_one"]) == 0
            and (float(r["abs_error"]) < 1e-12 if r["d"] == "1" else
                 float(r["abs_error"]) > .1) for r in boundary), "boundary and two worlds")
    deriv = read_rows(out/"derivatives.csv")
    for field in ("pullback_max", "tangent_max", "gram_max", "radial_max"):
        require(len(deriv) == 2 and max(numbers(deriv, field)) < 1e-8, field)
    jac = read_rows(out/"jacobians.csv")
    require(len(jac) == 2*len(k["dimensions"])*len(k["jacobian_widths"])*len(SEEDS),
            "missing empirical kernels")
    for d in k["dimensions"]:
        for m in ("I", "S"):
            means = []
            for width in k["jacobian_widths"]:
                group = [r for r in jac if r["d"] == str(d) and r["model"] == m
                         and int(r["width"]) == width]
                require(sorted(int(r["seed"]) for r in group) == SEEDS, "Jacobian seeds")
                means.append(numbers(group, "relative").mean())
            require(means[-1] < min(means[0], .05), "large-width Jacobian mean")
    cusp = read_rows(out/"cusps.csv")[-1]
    for key in ("independent", "shared"):
        require(abs(float(cusp[key])/float(cusp[key+"_ref"]) - 1) < .02, key + " cusp")
    fourier = read_rows(out/"fourier.csv")
    require(len(fourier) == 42 and max(numbers(fourier, "abs_error")) < 1e-10, "modes")
    grid = read_rows(out/"circle.csv")
    require(len(grid) == 8*len(k["circle_sizes"]), "missing regular grids")
    paired = [r for r in grid if r["model"] == "S" and int(r["n"]) % 2 == 0]
    require(max(numbers(paired, "rmse")) < 1e-8, "shared grid")
    r_i = [r for r in grid if r["model"] == "I"]
    for key, key_ref in (("rmse", "predicted"), ("measured_best", "predicted_best")):
        rows = [r for r in r_i if r[key]]
        require(max(abs(numbers(rows, key)/numbers(rows, key_ref)-1)) < 1e-5, key)
    for name in ("constant", "cosine", "sine", "mixed"):
        tail = [r for r in r_i if r["target"] == name and int(r["n"]) >= 128]
        slope = np.polyfit(np.log(numbers(tail, "n")), np.log(numbers(tail, "rmse")), 1)[0]
        require(-2.05 <= slope <= -1.95, name+" slope")
        require(abs(float(tail[-1]["n2_rmse"])/float(tail[-1]["constant"])-1) < .01,
                name+" constant")
    irregular = read_rows(out/"irregular.csv")
    require(len(irregular) == 2*len(SEEDS)*len(k["irregular_sizes"]), "irregular counts")
    require(all(float(r["rmse"]) >= float(r["lower"]) for r in irregular + r_i), "lower bound")
    original = read_rows(out/"explicit_inverse"/"circle.csv")
    misses = [r for r in original if r["model"] == "S" and int(r["n"]) % 2 == 0
              and float(r["rmse"]) > 1e-8]
    laplace_error = laplace_check(read_rows(out/"laplace_reference.csv"))
    print(f"Verified kernel results. Explicit inverse missed tolerance {len(misses)} times. "
          f"Worst independent Laplace check {laplace_error:.2g}.")


def close(a, b, what, tol=1e-10):
    require(np.allclose(a, b, rtol=tol, atol=tol), what)


def verify_training(out):
    from core import test_points, target
    from products import predict
    import training
    import support
    from collections import defaultdict

    fits = read_rows(out/"fits.csv")
    traces = defaultdict(list)
    for row in read_rows(out/"fits_trace.csv"):
        traces[row["run"]].append(row)
    specs = list(training.trials())
    require(len(fits) == len(specs) == len(traces) == 410, "missing fit rows")
    require(len([r for r in fits if r["condition"] == "main"]) == 240, "main factorial")
    require(len(read_rows(out/"paired_gaps.csv")) == 44, "planned contrasts")
    require(len(read_rows(out/"fit_summary.csv")) == 82, "planned groups")
    truths = {}
    for d in training.C["dimensions"]:
        for name in ("mixed", "quartic"):
            truths[d, name] = target(test_points(d), name)
    equal_error = []
    with np.load(out/"fits_predictions.npz", allow_pickle=False) as archive:
        require(len(archive.files) == len(fits), "predictions")
        for r, spec in zip(fits, specs, strict=True):
            key = spec.identifier
            require(r["run"] == key, "fit identity")
            trace = traces[key]
            require(int(trace[0]["step"]) == 0 and int(trace[-1]["step"]) == int(r["steps"]),
                    key+" checkpoints")
            require(float(r["train"]) >= 0. and np.isfinite(float(r["raw"])), "nonfinite "+key)
            close(float(trace[-1]["train"]), float(r["train"]), key+" train")
            require(int(r["fit"]) == int(float(r["train"]) <= training.C["train_fit_rms"]),
                    key+" fit criterion")
            pred = archive[key]
            name = "quartic" if spec.condition == "quartic" else "mixed"
            truth = truths[spec.d, name]
            require(pred.shape == truth.shape, key+" prediction shape")
            # Recalculate residuals from the raw predictions independently.
            n = len(pred)//2
            error = pred-truth
            even = .5*(error[:n]+error[n:])
            odd = .5*(error[:n]-error[n:])
            for field, vector in (("raw", error), ("even", even), ("odd", odd)):
                close(np.linalg.norm(vector)/np.sqrt(vector.size), float(r[field]), key+" "+field)
            require(float(r["split_error"]) < 1e-9, key+" decomposition")
            if r["even_bound"] != "":
                require(np.max(abs(even)) <= float(r["even_bound"])+1e-9, key+" stability")
            if spec.model == "S":
                require(float(r["matrix_error"]) < 1e-9, key+" quadratic matrix")
            if spec.condition == "mirror":
                require(float(r["odd"]) < 1e-8, key+" parity")
            if spec.condition == "equal":
                dual = training.Trial("half", spec.start, spec.d, spec.width, "S", spec.seed)
                equal_error.append(np.max(abs(pred-archive[dual.identifier])))
        require(len(equal_error) == 15 and max(equal_error) < 1e-7, "equal vs half-step")
        jumps = read_rows(out/"local_jumps.csv")
        require(len(jumps) == 10, "primary witnesses")
        with np.load(out/"primary_weights.npz", allow_pickle=False) as params:
            for r in jumps:
                key = r["run"]
                fit = next(f for f in fits if f["run"] == key)
                names = ("a", "u") if r["model"] == "S" else ("a", "u", "v")
                weights = tuple(params[key+"_"+block] for block in names)
                stored = predict(test_points(int(fit["d"])), weights, float(fit["scale"]))
                close(stored, archive[key], key+" checkpoint prediction")
                require(float(r["relative_error"]) < 1e-4, key+" local jump")
    for row in read_rows(out/"initialization_risk.csv"):
        require(float(row["min_raw_variance"]) > 0., "raw predictive variance")
        close(float(row["raw_theory"])**2,
              float(row["centered_rmse"])**2 + float(row["even_variance"])+float(row["odd_variance"]),
              "population mean squared error")
    for r in read_rows(out/"fit_diagnostics.csv"):
        if r["model"] == "S" and r["condition"] == "quartic":
            close(float(r["actual_train_rms"]), float(r["quadratic_train_floor"]), "quartic floor")
    disk = read_rows(out/"support.csv")
    require(len(disk) == len(list(support.trials())) == 25, "disk counts")
    expected_updates = support.C["epochs"] * int(np.ceil(support.C["n"]/support.C["batch"]))
    with np.load(out/"support_predictions.npz", allow_pickle=False) as archive:
        for row, spec in zip(disk, support.trials(), strict=True):
            require(row["run"] == spec.identifier and int(row["updates"]) == expected_updates,
                    "support fit checks")
            p, q = archive[row["run"]]
            close(q, (2 if spec.model == "MLP" else 4)*p, "radius prediction")
            close(np.sqrt(np.mean((q/4-1)**2)), float(row["r2_raw"]), "support relative RMSE")
    print(f"Verified {len(fits)} product fits and {len(disk)} disk fits. "
          f"Maximum equal-factor discrepancy {max(equal_error):.3g}.")
