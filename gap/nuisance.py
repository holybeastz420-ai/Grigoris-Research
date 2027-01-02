"""Secondary length control: classifier trained across all horizontal phases."""
import argparse

import numpy as np
import pandas as pd
import torch

from conflict import classifiers, score
from fit import sample_path
from orbit import judge, recenter
from pilot import CACHE, RESULTS, clf_lib, data, model, net


def roll_data(name, n, seed):
    assert name == "length"
    x, c, z = data.dataset(name, n, seed)
    shifts = np.random.default_rng(91000+seed).integers(0, 16, n)
    return np.stack([np.roll(img, j, axis=1) for img, j in zip(x, shifts)]), c, z


def augmented():
    ans = []
    orig = clf_lib.dataset
    clf_lib.dataset = roll_data
    try:
        for k in range(3):
            path = CACHE / f"ck/classifier_rolled_{k}.pt"
            if path.exists():
                m = clf_lib.Clf()
                m.load_state_dict(torch.load(path, weights_only=True))
            else:
                m = clf_lib.train_clf("length", k)
                torch.save(m.state_dict(), path)
            ans.append(m.eval().requires_grad_(False))
    finally:
        clf_lib.dataset = orig
    return ans


@torch.no_grad()
def classifier_check(cl):
    n = 512
    rows = []
    for kind, nets in [("center", classifiers("length")), ("roll", cl)]:
        for test, renderer in [("center", data.dataset), ("roll", roll_data)]:
            x, c, _ = renderer("length", n, 481)
            x, c = torch.tensor(x)[:, None], torch.tensor(c)
            torch.manual_seed(98)
            noise = torch.randn_like(x)
            for sigma in (.1, .6, 1., 2., 4.):
                s = torch.full((n,), sigma)
                q = (x+sigma*noise)/(sigma**2+net.SD**2)**.5
                logits = torch.stack([m(q, s.log()/4) for m in nets]).mean(0)
                rows.append(dict(train=kind, test=test, sigma=sigma, n=n,
                                 correct=(logits.argmax(1) == c).sum().item()))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "nuisance_accuracy.csv", index=False)
    print(df.pivot(index=["train", "test"], columns="sigma", values="correct"), flush=True)


def sample(cl, arch, seed):
    m = model(arch, "length", seed)
    tables = []
    for lam in ([0, 1, 3, 10, 30] if seed == 0 else [0, 3]):
        tag = f"cg{lam}" if lam == 0 else f"aug{lam}"
        path = sample_path(arch, "length", seed, tag)
        if not path.exists():
            x = clf_lib.sample_cg(m, cl, 120, lam, seed=3)
            assert np.isfinite(x).all()
            np.save(path, x)
        x = np.load(path)
        df = score(x, "length", tag)
        df["aligned_valid"], df["aligned_middle"] = judge(recenter(x), "length")
        tables.append(df.assign(arch=arch, seed=seed, lam=lam))
        print(arch, seed, lam, df[["valid", "middle", "aligned_valid", "aligned_middle"]].sum().tolist(),
              flush=True)
    pd.concat(tables).to_csv(RESULTS / f"conflict/{arch}_length_{seed}_aug.csv.gz", index=False,
                             compression=dict(method="gzip", mtime=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="torus,coord,pilot")
    p.add_argument("--seeds", default="0")
    a = p.parse_args()
    cl = augmented()
    if "0" in a.seeds.split(","):
        classifier_check(cl)
    for seed in map(int, a.seeds.split(",")):
        for arch in a.arch.split(","):
            sample(cl, arch, seed)
