"""Fit networks and save fixed-noise batches in the local cache."""
import argparse
import json
import time

import numpy as np

from pilot import CACHE, RESULTS, model, net, path, train


def sample_path(arch, name, seed, w):
    return CACHE / "draws" / f"{arch}_{name}_{seed}_{w}.npy"


def fit(arch, name, seed, modes):
    (CACHE / "draws").mkdir(exist_ok=True, parents=True)
    (RESULTS / "fits").mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    key = f"{arch}_{name}_{seed}"
    if path(arch, name, seed).exists():
        m = model(arch, name, seed)
    else:
        m = train(arch, name, seed)
        record = dict(arch=arch, name=name, seed=seed, steps=2000, n=6000,
                      batch=64, params=sum(p.numel() for p in m.parameters()))
        (RESULTS / f"fits/{key}.json").write_text(json.dumps(record) + "\n")
        print(key, "fit sec", round(time.monotonic()-start, 2), flush=True)
    for w in modes:
        out = sample_path(arch, name, seed, w)
        if not out.exists():
            x = net.sample(m, 160, float(w) if w[0].isdigit() else w, seed=1)
            assert np.isfinite(x).all()
            np.save(out, x)
            print(key, w, "elapsed", round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch")
    p.add_argument("names")
    p.add_argument("seeds")
    p.add_argument("--modes", default="2,c0,c1,u")
    a = p.parse_args()
    for seed in map(int, a.seeds.split(",")):
        for name in a.names.split(","):
            for arch in a.arch.split(","):
                fit(arch, name, seed, a.modes.split(","))
