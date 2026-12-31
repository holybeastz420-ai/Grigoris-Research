"""Independent finite-difference and Hessian check of 01-stationarity.md."""
import csv
from pathlib import Path

import mpmath as mp


def check(t):
    mu = mp.mpf("0.5")
    step = mp.mpf("1e-20")

    def h(z):
        return z / (1 + mp.exp(-z))

    s = mp.sigmoid(t)
    b = mp.sqrt(t * h(t) / (s + t * s * (1 - s)))
    label = b * (h(t) + mu / h(t))
    point = mp.matrix([b, -b, t, t])

    def loss(v1, v2, g1, g2):
        error = (v1 * h(g1) - label) ** 2 + (v2 * h(g2) + label) ** 2
        return (error + mu * (v1**2 + v2**2 + g1**2 + g2**2)) / 2

    def grad(i):
        delta = mp.eye(4)[:, i] * step
        return (loss(*(point + delta)) - loss(*(point - delta))) / (2 * step)

    max_grad = max(abs(grad(i)) for i in range(4))
    hessian = mp.matrix(4)
    for i in range(4):
        for j in range(i + 1):
            orders = tuple(int(k == i) + int(k == j) for k in range(4))
            hessian[i, j] = hessian[j, i] = mp.diff(loss, tuple(point), orders)
    smallest = mp.eigsy(hessian, eigvals_only=True)[0]
    v, g = point[:2], point[2:]
    angle = mp.fdot(v, g) / (mp.norm(v) * mp.norm(g))
    return [t, s * (1 - s), angle, max_grad, smallest,
            int(max_grad < 1e-30 and smallest > 0 and abs(angle) < 1e-30)]


def main(path):
    with mp.workdps(80), open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["T", "sigmoid_derivative", "cosine", "max_abs_gradient",
                         "min_hessian_eigenvalue", "pass"])
        rows = [check(t) for t in (4, 8, 16, 32)]
        for row in rows:
            writer.writerow([mp.nstr(value, 14) for value in row])
        if not all(row[-1] for row in rows):
            raise ArithmeticError("stationary check failed")


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1] / "results" / "stationary.csv")
