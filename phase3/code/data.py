"""Data generators. All preprocessing fits use the training split only."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json

import numpy as np

from common import HERE

CFG = json.loads((HERE / "training.json").read_text())


@dataclass(frozen=True)
class Data:
    x: np.ndarray
    y: np.ndarray
    xt: np.ndarray
    yt: np.ndarray
    even: np.ndarray | None = None
    odd: np.ndarray | None = None
    split: np.ndarray | None = None

    def digest(self):
        h = hashlib.sha256()
        for a in (self.x, self.y, self.xt, self.yt, self.split):
            if a is not None:
                h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()


def rotation(rng, d):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def digits(seed, d, n):
    from sklearn.datasets import load_digits
    x, label = load_digits(return_X_y=True)
    ids = np.random.default_rng([seed, 301]).permutation(len(x))
    train, test = ids[:n], ids[n:]
    assert len(x) == 1797 and not set(train) & set(test)
    mean = x[train].mean(axis=0)
    _, s, vt = np.linalg.svd(x[train] - mean, full_matrices=False)
    # Canonical signs make the PCA coordinate convention explicit.
    sign = np.sign(vt[np.arange(d), np.argmax(np.abs(vt[:d]), axis=1)])
    projection = (vt[:d].T * sign) * (np.sqrt(n) / s[:d])

    def transform(a):
        z = (a - mean) @ projection
        return np.sqrt(d) * z / np.linalg.norm(z, axis=1, keepdims=True)

    y = 2. * (label % 2) - 1.
    return Data(transform(x[train]), y[train], transform(x[test]), y[test], split=ids)


@lru_cache(maxsize=12)
def data(task, seed):
    d, n, t = CFG["d"], CFG["train"], CFG["test"]
    if task == "digits":
        return digits(seed, d, CFG["digit_train"])
    x = np.random.default_rng([seed, 302]).standard_normal((n + t, d))
    z = x @ rotation(np.random.default_rng([seed, 303]), d)
    odd = np.zeros(len(z))
    if task == "energy":
        even = ((z[:, :4]**2).sum(axis=1) - 4) / np.sqrt(8.)
    elif task == "interaction":
        even = (z[:, 0] * z[:, 1] + z[:, 2] * z[:, 3]) / np.sqrt(2.)
    elif task == "mixed":
        even = .6 * (z[:, 5] * z[:, 6] + z[:, 7] * z[:, 8]) / np.sqrt(2.)
        odd = .8 * z[:, 4]
    else:
        raise ValueError(task)
    y = even + odd
    return Data(x[:n], y[:n], x[n:], y[n:], even[n:], odd[n:])
