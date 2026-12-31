"""Shared designs, targets, linear algebra and reproducible CSV output."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
SEEDS = CONFIG["seeds"]
RTOL = CONFIG["kernel"]["pinv_rtol"]


def write_rows(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as handle:
        out = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            if row.keys() != rows[0].keys():
                raise ValueError(f"Inconsistent columns at {path}")
            out.writerow(row)


def read_rows(path):
    with Path(path).open(newline="", encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def confidence(samples):
    """Two-sided 95% t interval over independent seeds. Never drop failures."""
    x = np.asarray(samples, dtype=float)
    if len(x) != len(SEEDS):
        raise ValueError(f"Expected {len(SEEDS)} observations, got {len(x)}")
    center = np.mean(x)
    delta = student.ppf(.975, df=len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return center, center - delta, center + delta


def rms(x, axis=None):
    return np.sqrt(np.mean(np.square(x), axis=axis))


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def paired(lines):
    return np.concatenate([lines, -lines])


def circle(angles):
    return np.column_stack([np.cos(angles), np.sin(angles)])


def designs(d):
    """Unique representatives followed by negative copies of the indicated subset."""
    axes = np.eye(d)
    i, j = np.triu_indices(d, 1)
    plus = (axes[i] + axes[j]) / np.sqrt(2.)
    minus = (axes[i] - axes[j]) / np.sqrt(2.)
    minimal = np.vstack([axes, plus])
    balanced = np.vstack([minimal, minus])
    return {
        "axes": paired(axes),
        "single": minimal,
        "axes_paired": np.vstack([minimal, -axes]),
        "one_missing": np.vstack([minimal, -minimal[:-1]]),
        "minimal": paired(minimal),
        "extra_single": np.vstack([balanced, -minimal]),
        "balanced": paired(balanced),
    }


def test_points(d):
    n = CONFIG["directions_per_half"]
    if d == 2:
        half = circle(np.pi * (np.arange(n) + .375) / n)
    else:
        rng = np.random.default_rng(CONFIG["test_seed_base"] + d)
        half = unit(rng.standard_normal((n, d)))
    return paired(half)


def check_disjoint(train, test):
    if np.max(np.abs(train @ test.T)) >= 1. - 1e-12:
        raise ValueError("Test line overlaps a training line.")


def matrices(d):
    """Population RMS on a uniform sphere is exactly one for every output."""
    rng = np.random.default_rng(CONFIG["target_seed_base"] + d)
    rotation = np.linalg.qr(rng.standard_normal((d, d)))[0]
    mixed = (rotation * np.linspace(-.75, 1.25, d)) @ rotation.T
    cross = np.zeros((d, d))
    cross[1, 0] = cross[0, 1] = .5

    def normalize(a):
        return a / np.sqrt((np.trace(a)**2 + 2 * np.sum(a*a)) / (d * (d+2)))

    return {"constant": np.eye(d), "cross": normalize(cross), "mixed": normalize(mixed)}


def quadratic(x, a):
    return np.sum((x @ a) * x, axis=-1)


def target(x, name):
    d = x.shape[1]
    if name == "quartic":
        # E[x_1^8] on the sphere is 105 / (d(d+2)(d+4)(d+6)).
        return x[:, 0]**4 * np.sqrt(d * (d+2) * (d+4) * (d+6) / 105.)
    return quadratic(x, matrices(d)[name])


def svec(a):
    """Frobenius-isometric coordinates on symmetric matrices, any batch shape."""
    i, j = np.triu_indices(a.shape[-1], 1)
    return np.concatenate([np.diagonal(a, axis1=-2, axis2=-1), np.sqrt(2.) * a[..., i, j]], axis=-1)


def lift(x):
    return svec(x[:, :, None] * x[:, None, :])


def paired_lines(x):
    i, _ = np.where(np.triu(x @ x.T < -1. + 1e-12, 1))
    return x[i]


def membership(lines, a):
    """Recoverability from the paired projectors after the S even-section map."""
    projectors = lines[:, :, None] * lines[:, None, :]
    basis = svec(.25 * np.eye(len(a)) + 1.5 * projectors)
    b = svec(a)
    c = np.linalg.lstsq(basis.T, b, rcond=RTOL)[0]
    return np.linalg.norm(c @ basis - b) / np.linalg.norm(b)


def spectral_solve(gram, rhs=None, *, explicit=False):
    """Apply a PSD pseudoinverse. Explicit mode documents the first numerical attempt."""
    values, vectors = np.linalg.eigh((gram + gram.T) / 2)
    keep = values > RTOL * values[-1]
    if values[0] < -10 * RTOL * values[-1]:
        raise ValueError(f"Indefinite Gram matrix: minimum eigenvalue {values[0]}")
    basis = vectors[:, keep]
    if rhs is None or explicit:
        inv = (basis / values[keep]) @ basis.T
        result = inv if rhs is None else inv @ rhs
    else:
        # Small eigenvalues cause cancellation if the full inverse is formed first.
        result = (basis / values[keep]) @ (basis.T @ rhs)
    return result, int(keep.sum()), values[-1] / values[keep][0], values[0]


def metrics(pred, y):
    """The test order must be all x followed by their negatives. Target is even."""
    left, right = np.split(pred, 2)
    yl, yr = np.split(y, 2)
    if np.max(np.abs(yl - yr)) > 1e-12:
        raise ValueError("Expected an even target.")
    even_residual = .5 * (left + right) - yl
    odd = .5 * (left - right)
    raw = rms(pred - y)
    return dict(raw=raw, even=rms(even_residual), odd=rms(odd),
                max_abs=np.max(np.abs(pred - y)),
                max_even=np.max(np.abs(even_residual)),
                split_error=abs(raw**2 - rms(even_residual)**2 - rms(odd)**2))
