"""Independent Gauss–Hermite check of feature energy, both rates and root brackets."""
import csv

import numpy as np
from scipy.special import roots_hermitenorm

from common import RESULTS
from forecast import RHO, predict


def check():
    x, weights = roots_hermitenorm(160)
    w = weights[:, None] * weights[None, :] / (2*np.pi)
    s, z = x[:, None], x[None, :]

    def mean(a):
        return np.sum(w*a)

    errors = []
    with (RESULTS / "forecast.csv").open() as file:
        predictions = list(csv.DictReader(file))
    assert len(predictions) == 6
    for row in predictions:
        d, gate = int(row["d"]), row["gate"]
        current = predict(d, gate)
        for col in row.keys() - {"gate"}:
            np.testing.assert_allclose(current[col], float(row[col]), atol=1e-13, rtol=1e-12)
        # Rotational symmetry lets us orient a single pair in the first two dimensions.
        # Project its centered feature onto an orthonormal Hermite basis there.
        for rho, arm in zip(RHO, ("low", "high")):
            g = {"bilinear": s, "reglu": np.maximum(0, s),
                 "swiglu": s/(1 + np.exp(-s))}[gate]
            h = g * (rho*s + np.sqrt(1-rho*rho)*z)
            h = h - mean(h)
            total = mean(h*h)
            a = mean(h * (s*s-1)) / np.sqrt(2.)
            b = mean(h * (z*z-1)) / np.sqrt(2.)
            c = mean(h*s*z)
            radial = (a+b)**2 / d
            rest = a*a+b*b+c*c-radial
            rates = [total, radial/total, rest/(d*(d+1)/2-1)/total]
            recorded = [float(row[arm+"_"+k]) for k in ("energy", "R", "T")]
            errors.extend(np.abs(np.array(rates)-recorded))
        # Check graph normalization and the discrete sign switch by scalar updates.
        for graph in ("path", "star"):
            mat = np.eye(d)
            for i in range(1, d):
                j = i-1 if graph == "path" else 0
                mat[i, j] = mat[j, i] = 1.
            mat /= np.sqrt(6*d-4)
            assert abs(2*np.linalg.norm(mat)**2 - 1) < 1e-12
            p = 2*np.trace(mat)**2/d
            assert abs(p - float(row["p"])) < 1e-12
        curves, unscaled = [], []
        for arm in ("low", "high"):
            rate = np.array([float(row[arm+"_R"]), float(row[arm+"_T"])])
            for buf, factor in [(curves, 1.),
                                (unscaled, float(row["low_lr"])/float(row[arm+"_lr"]))]:
                residual = np.sqrt([p, 1-p])
                trajectory = []
                for _ in range(int(row["late"])):
                    residual -= factor*rate*residual
                    trajectory.append(residual @ residual)
                buf.append(trajectory)
        delta = np.subtract(curves[1], curves[0])
        assert np.array_equal(delta > 0, np.arange(1, len(delta)+1) > float(row["cross"]))
        assert np.all(np.subtract(unscaled[1], unscaled[0]) < 0)
        for name in ("early", "late"):
            assert abs(delta[int(row[name])-1] - float(row["delta_"+name])) < 1e-12
    print("Largest energy/rate discrepancy", max(errors))
    assert max(errors) < 1e-11


if __name__ == "__main__":
    check()
