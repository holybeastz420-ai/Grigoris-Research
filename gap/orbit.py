"""Secondary checks on symmetry. Same saved draws. No guidance tuning."""
import argparse

import numpy as np
import pandas as pd
import torch

from conflict import library
from fit import sample_path
from pilot import RESULTS, data, model, net


def recenter(x):
    """Use only horizontal first circular moment. No search over z or templates."""
    fg = np.maximum(x, 0.)  # retain intensities > 0.5 in displayed [0,1] units
    mass = fg.sum(1)
    phase = 2*np.pi*(np.arange(16)+.5)/16
    v = mass @ np.exp(1j*phase)
    center = (np.angle(v) % (2*np.pi)) * (16/(2*np.pi))
    delta = np.rint(8-center).astype(int)
    delta[np.abs(v) < 1.e-6] = 0
    return np.stack([np.roll(img, step, axis=1) for img, step in zip(x, delta)])


def judge(x, name):
    z, e, ok = data.judge(x, library(name), .06)
    return ok, ok & (z > .25) & (z < .75)


def orbit_test(x, name):
    aligned_valid, aligned_middle = [np.nan]*2
    if name == "length":
        ok, mid = judge(recenter(x), name)
        aligned_valid, aligned_middle = ok.mean(), mid.mean()
    batch = np.stack([judge(np.roll(x, k, axis=2), name) for k in range(16)])
    valid, middle = batch.mean(0)
    return dict(valid=batch[0, 0].mean(), middle=batch[0, 1].mean(),
                orbit_valid=valid.mean(), orbit_middle=middle.mean(),
                aligned_valid=aligned_valid, aligned_middle=aligned_middle,
                residual_middle=(batch[0, 1]-middle).mean())


@torch.no_grad()
def branch_difference(m, name):
    x, _, _ = data.dataset(name, 128, 439)
    torch.manual_seed(934)
    x = torch.from_numpy(x)[:, None]
    g = torch.randn_like(x)
    for sigma in (.6, 1., 2., 4., 12.):
        s = torch.full((len(x),), sigma)
        a, b, u = [net.den(m, x+g*sigma, s, torch.full((len(x),), j)) for j in (0, 1, 2)]
        yield dict(sigma=sigma, class_rmse=(a-b).square().mean().sqrt().item(),
                   guidance_rmse=(a+b-2*u).square().mean().sqrt().item())


def run(archs, seeds):
    test, diff = [], []
    for name in ("length", "position"):
        # Exact cyclic null for ideal middle renderings to calibrate the original
        # fixed-center criterion. Not the theoretical maximum for arbitrary images.
        rng = np.random.default_rng(113)
        x = np.stack([data.render(name, z, rng.random(), rng.random())
                      for z in rng.uniform(.35, .65, 320)]).astype("f4")
        test.append(dict(arch="ideal", task=name, seed=-1, mode="true", **orbit_test(x, name)))
        for arch in archs:
            for seed in seeds:
                if not sample_path(arch, name, seed, "2").exists():
                    continue
                meta = dict(arch=arch, task=name, seed=seed)
                for info in branch_difference(model(arch, name, seed), name):
                    diff.append(dict(**meta, **info))
                for mode in ("u", "2", "cg0", "cg3"):
                    path = sample_path(arch, name, seed, mode)
                    if path.exists():
                        test.append(dict(**meta, mode=mode, **orbit_test(np.load(path), name)))
    table = pd.DataFrame(test)
    table.to_csv(RESULTS / "orbit.csv", index=False)
    pd.DataFrame(diff).to_csv(RESULTS / "branch_gap.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="pilot,nomix,torus,coord")
    p.add_argument("--seeds", default="0,1,2")
    a = p.parse_args()
    run(a.arch.split(","), list(map(int, a.seeds.split(","))))
