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
