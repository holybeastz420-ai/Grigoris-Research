"""Check exact empirical g = d0 + d1 - du against the fitted denoiser."""
import argparse

import numpy as np
import pandas as pd
import torch

from pilot import CACHE, RESULTS, data, model, net
from fit import sample_path
from conflict import score
from stab import from_noise_level


class Exact:
    def __init__(self, name, seed):
        arr, label, _ = data.dataset(name, 6000, seed)
        x = torch.from_numpy(arr).double().flatten(1) + 1.
        self.cloud = [x[label == i] for i in (0, 1)]
        self.bias = [c.square().sum(1) * (-.5) for c in self.cloud]
        self.mass = tuple(float(op(x.sum(1)/2)) for op in (torch.min, torch.max))

    def means(self, y, sigma):
        flat = y.double().flatten(1) + 1.
        values = [(flat @ c.T + b) / sigma**2 for c, b in zip(self.cloud, self.bias)]
        means = [(v.softmax(1) @ c).view_as(y) - 1. for v, c in zip(values, self.cloud)]
        p = torch.stack([v.logsumexp(1) for v in values], 1).softmax(1)[:, 0, None, None, None]
        a, b = means
        u = a*p + b*(1-p)
        g = a + b - u
        torch.testing.assert_close(g, a*(1-p) + b*p, atol=1.e-10, rtol=1.e-9)
        mass = ((g+1)/2).sum((1, 2, 3))
        assert self.mass[0]-1.e-6 <= mass.min() and mass.max() <= self.mass[1]+1.e-6
        return a, b, u, g


def stats(x):
    fg = ((x+1)/2)[:, 0]
    return {"mass": fg.sum((1, 2)), "peak": fg.amax((1, 2)),
            "strip": fg[:, :, 7:9].sum((1, 2)),
            "energy": fg.square().sum((1, 2)),
            "visible": (fg > .5).sum((1, 2))}


@torch.no_grad()
def trace(arch, seed):
    name = "position"
    exact = Exact(name, seed)
    m = model(arch, name, seed)
    key = f"{arch}_{name}_{seed}"
    print(key, "empirical mass bounds", exact.mass)
    # Keep calls to the original sampler. Inspect each predictor (not corrector)
    # at a fixed subset of steps for the same underlying 160 noise fields.
    history = []
    native = net.den
    buf = []
    count = 0

    def record(m, x, s, c):
        nonlocal count
        idx = count // 3
        count += 1
        y = native(m, x, s, c)
        if idx % 2 == 0 and idx//2 in (0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39):
            assert c.unique().item() == len(buf)
            buf.append(y)
            if len(buf) == 3:
                a, b, u = buf
                g = u+2*(.5*(a+b)-u)
                true = exact.means(x, float(s[0]))
                for tag, f, q in zip(["left", "right", "uncond", "guided"], [a, b, u, g], true):
                    row = dict(step=idx//2, sigma=s[0].item(), branch=tag, sample=np.arange(len(g)),
                               rmse=(f-q).square().mean((1, 2, 3)).sqrt().numpy())
                    for prefix, arr in [("learned", f), ("true", q)]:
                        for k, v in stats(arr).items():
                            row[prefix+"_"+k] = v.numpy()
                    history.append(pd.DataFrame(row))
                buf.clear()
        return y

    net.den = record
    try:
        y = net.sample(m, 160, 2., seed=1)
    finally:
        net.den = native
    np.testing.assert_array_equal(y, np.load(sample_path(arch, name, seed, "2")))
    assert count == 3*79
    df = pd.concat(history)
    df.to_csv(RESULTS / f"conflict/{key}_branches.csv.gz", index=False,
              compression=dict(method="gzip", mtime=0))
    print(df.groupby(["step", "branch"])[["learned_mass", "true_mass", "learned_peak",
                                         "true_peak", "learned_strip", "rmse"]].mean().tail(8))


@torch.no_grad()
def exact_trajectory(seed):
    exact = Exact("position", seed)
    native = net.den
    calls = []

    def bayes(m, x, s, c):
        if not calls:
            calls.extend(exact.means(x, s[0].item())[:3])
        assert c.unique().item() == 3-len(calls)
        return calls.pop(0).float()

    net.den = bayes
    try:
        y = net.sample(None, 160, 2., seed=1)
    finally:
        net.den = native
    assert np.max(np.abs(y[:, :, 7:9]+1.)) <= 1.e-5
    np.save(sample_path("exact", "position", seed, "2"), y)
    df = score(y, "position", "2")
    df["unclipped_mass"] = ((y+1)/2).sum((1, 2))
    df.to_csv(RESULTS / f"conflict/exact_position_{seed}.csv", index=False)
    print("exact", df[["valid", "middle", "none" if "none" in df else "pieces",
                        "unclipped_mass"]].mean())


def planted(arch, name, seed):
    m = model(arch, name, seed)
    rng = np.random.default_rng(5)
    z = rng.uniform(.4, .6, 96)
    x = np.stack([data.render(name, u, rng.random(), rng.random()) for u in z]).astype("f4")
    tables = []
    for sigma in (.3, .6, 1., 2., 4.):
        for w in ("u", 2.):
            out = from_noise_level(m, x, sigma, w)
            df = score(out, name, str(w))
            df["sigma"], df["z0"] = sigma, z
            tables.append(df)
    table = pd.concat(tables)
    table.to_csv(RESULTS / f"conflict/{arch}_{name}_{seed}_planted.csv.gz", index=False,
                 compression=dict(method="gzip", mtime=0))
    print(name, table.groupby(["mode", "sigma"])[["valid", "middle"]].sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="pilot")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", default="trace,exact,planted")
    a = p.parse_args()
    (RESULTS / "conflict").mkdir(exist_ok=True, parents=True)
    (CACHE / "draws").mkdir(exist_ok=True, parents=True)
    if "trace" in a.only:
        trace(a.arch, a.seed)
    if "exact" in a.only:
        exact_trajectory(a.seed)
    if "planted" in a.only:
        for name in ["position", "length"]:
            planted(a.arch, name, a.seed)
