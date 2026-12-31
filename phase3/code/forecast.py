"""Parameter-free population prediction. This file never samples or fits a network."""
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit

from common import RESULTS, write_table

DIMENSIONS = (8, 12)
GATES = ("bilinear", "reglu", "swiglu")
RHO = (.5, .9)
NORMALIZED_LR = 1.


def moments(gate):
    # k is the coefficient of the odd part of phi, A=E[phi^2], B=E[Z^2 phi^2].
    if gate == "bilinear":
        return 1., 1., 3.
    if gate == "reglu":
        return .5, .5, 1.5
    if gate != "swiglu":
        raise ValueError(gate)

    def moment(power):
        def f(z):
            return z**power * expit(z)**2 * math.exp(-z*z/2) / math.sqrt(2*math.pi)
        return quad(f, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
    return .5, moment(2), moment(4)


def rates(d, gate, rho):
    k, a, b = moments(gate)
    r = rho**2
    energy = a + (b-a-k*k) * r
    radial = 2*k*k*r/d
    traceless = 2*k*k*(1+(1-2/d)*r)/((d-1)*(d+2))
    return dict(energy=energy, lr=NORMALIZED_LR/energy,
                R=NORMALIZED_LR*radial/energy, T=NORMALIZED_LR*traceless/energy)


def risk(p, rate, t):
    return p*(1-rate["R"])**(2*t) + (1-p)*(1-rate["T"])**(2*t)


def predict(d, gate):
    p = d/(3*d-2)
    low, high = (rates(d, gate, r) for r in RHO)
    assert 0 < high["T"] < low["T"] < low["R"] < high["R"] < 1

    def delta(t):
        return risk(p, high, t) - risk(p, low, t)

    assert delta(1) < 0
    upper = 2.
    while delta(upper) <= 0:
        upper *= 2
    root = brentq(delta, 1., upper, xtol=1e-12)
    early, late = round(root/3), math.ceil(2*root)
    fields = dict(d=d, gate=gate, p=p, cross=root, early=early, late=late,
                  delta_early=delta(early), delta_late=delta(late))
    for name, rate in [("low", low), ("high", high)]:
        fields.update({f"{name}_{k}": v for k, v in rate.items()})
    return fields


if __name__ == "__main__":
    rows = [predict(d, gate) for d in DIMENSIONS for gate in GATES]
    for row in rows:
        print(row["d"], row["gate"], "cross", round(row["cross"], 3),
              "forecast", [(row[label], round(row["delta_" + label], 4)) for label in ("early", "late")])
    write_table(RESULTS / "forecast.csv", rows)
