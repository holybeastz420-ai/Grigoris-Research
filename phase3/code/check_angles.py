"""Post-grid algebra check for the local angular derivative. No model fitting."""
import numpy as np

from common import RESULTS, write_table
from gated import Weights, train_state


def check():
    rng = np.random.default_rng(297)
    x = rng.normal(size=(100, 5))
    x = np.concatenate((x, -x))
    y = x[:, 0]**2 - .3*x[:, 1]**2 + .6*x[:, 0]*x[:, 1]
    a0 = x.T @ ((y-y.mean())[:, None]*x)/len(x)
    plane = np.linalg.qr(rng.normal(size=(5, 2)))[0]
    tr = np.trace(plane.T @ a0 @ plane)
    theta = np.arange(32) * np.pi / 16
    frame = np.column_stack((np.cos(theta), np.sin(theta)))
    g = frame @ plane.T
    z = np.column_stack((-frame[:, 1], frame[:, 0])) @ plane.T
    m = len(g)
    rows = []
    for gate, k in [("bilinear", 1.), ("reglu", .5), ("swiglu", .5)]:
        for c in [-.8, -.2, .2, .8]:
            v = c*g + np.sqrt(1-c*c)*z
            w = Weights(g, v, np.zeros(m))
            deriv = train_state(x, y, w, gate)[-1]
            assert np.count_nonzero(deriv.g) == np.count_nonzero(deriv.v) == 0

            def velocity(h):
                cur = Weights(g, v, -h*deriv.a)
                step = train_state(x, y, cur, gate)[-1]
                return -np.sign(c) * ((step.g*(v-c*g)).sum(axis=1) + (step.v*(g-c*v)).sum(axis=1))

            eps = 1e-4
            actual = (velocity(eps) - velocity(-eps)) / (2*eps)
            predicted = k*k/m*np.sign(c)*(1-c*c)*((g @ a0)*v).sum(axis=1)*tr
            avg = k*k/(2*m)*abs(c)*(1-c*c)*tr**2
            rows.append(dict(gate=gate, cosine=c, formula=avg, differentiated=actual.mean(),
                             max_abs_error=np.max(abs(actual-predicted))))
            np.testing.assert_allclose(predicted, actual, atol=1e-11, rtol=0.)
            np.testing.assert_allclose(avg, actual.mean(), atol=1e-11, rtol=0.)
    write_table(RESULTS / "angular_check.csv", rows)
    print("Angular derivative verified, max discrepancy", max(r["max_abs_error"] for r in rows))


if __name__ == "__main__":
    check()
