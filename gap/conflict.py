"""Fixed scoring, matched classifier guidance and shift tests on the pilot."""
import argparse
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from pilot import CACHE, RESULTS, clf_lib, data, model, net
from dots import evaluate
from fit import sample_path


def classifiers(name):
    ans = []
    for k in range(3):
        out = CACHE / f"ck/classifier_{name}_{k}.pt"
        if out.exists():
            clf = clf_lib.Clf()
            clf.load_state_dict(torch.load(out, weights_only=True))
        else:
            clf = clf_lib.train_clf(name, k)
            torch.save(clf.state_dict(), out)
        ans.append(clf.requires_grad_(False).eval())
    return ans


@lru_cache(2)
def library(name):
    return data.library(name)


def score(img, name, mode):
    z, e, ok = data.judge(img, library(name), .06)
    df = pd.DataFrame(dict(mode=mode, sample=np.arange(len(z)), fit=z, err=e, valid=ok,
                           middle=ok & (z > .25) & (z < .75),
                           left=ok & (z <= .25), right=ok & (z >= .75)))
    if name == "position":
        other = evaluate(img, original=(z, e, ok))
        df = pd.concat([df, other.drop(columns=["mse", "tz", "template", "tcore"])], axis=1)
    if name == "length":
        # Minimize over every integer horizontal roll. Leave all else unchanged.
        rz, re, rk = (v.copy() for v in (z, e, ok))
        for shift in range(1, 16):
            zz, ee, kk = data.judge(np.roll(img, shift, axis=2), library(name), .06)
            use = ee < re
            rz[use], re[use], rk[use] = zz[use], ee[use], kk[use]
        df["roll_fit"], df["roll_err"], df["roll_valid"] = rz, re, rk
        df["roll_middle"] = rk & (rz > .25) & (rz < .75)
        df["roll_left"] = rk & (rz <= .25)
        df["roll_right"] = rk & (rz >= .75)
    return df


@torch.no_grad()
def shift_test(m, name):
    x = torch.tensor(data.dataset(name, 64, 387)[0])[:, None]
    torch.manual_seed(91)
    noise = torch.randn_like(x)
    c = torch.full((len(x),), 2)
    rows = []
    for sigma in (.1, .6, 1., 2., 4., 12.):
        s = torch.full((len(x),), sigma)
        q = x + sigma*noise
        f = net.den(m, q, s, c)
        base = (f-f.mean((2, 3), keepdim=True)).square().mean().sqrt().item()
        for shift in (1, 4, 6):
            g = net.den(m, q.roll(shift, 3), s, c).roll(-shift, 3)
            rms = (g-f).square().mean().sqrt().item()
            rows.append(dict(sigma=sigma, shift=shift, abs_rmse=rms,
                             spatial_rms=base, relative=rms/base))
    return pd.DataFrame(rows)


def guide(arch, name, seed, grid):
    key = f"{arch}_{name}_{seed}"
    folder = RESULTS / "conflict"
    folder.mkdir(exist_ok=True, parents=True)
    m = model(arch, name, seed)
    shift_test(m, name).to_csv(folder / (key+"_shift.csv"), index=False)
    samples = []
    start = time.monotonic()
    if grid:
        cl = classifiers(name)
        for lam in grid:
            tag = f"cg{lam}"
            out = sample_path(arch, name, seed, tag)
            if not out.exists():
                arr = clf_lib.sample_cg(m, cl, 120, lam, seed=3)
                assert np.isfinite(arr).all()
                np.save(out, arr)
            print(key, tag, "sec", round(time.monotonic()-start, 1), flush=True)
    for mode in ("c0", "c1", "u", "2", "cg0", "cg1", "cg3", "cg10", "cg30"):
        out = sample_path(arch, name, seed, mode)
        if out.exists():
            samples.append(score(np.load(out), name, mode))
    if not samples:
        return
    df = pd.concat(samples, ignore_index=True)
    df.to_csv(folder / (key+".csv.gz"), index=False, compression=dict(method="gzip", mtime=0))
    stats = df.groupby("mode", sort=False)
    summary = stats[[k for k in ("valid", "middle", "left", "right", "circle", "mid", "core",
                                "tmid", "roll_valid", "roll_middle", "roll_left", "roll_right")
                     if k in df]].sum()
    summary.insert(0, "n", stats.size())
    if "pieces" in df:
        summary["none"] = stats.pieces.apply(lambda s: (s == 0).sum())
        summary["multi"] = stats.pieces.apply(lambda s: (s > 1).sum())
        summary["median_mass"] = stats.mass.median()
        summary["median_peak"] = stats.peak.median()
    print(key, summary.round(3).to_string(), sep="\n", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch")
    p.add_argument("names")
    p.add_argument("seeds")
    p.add_argument("--grid", default="0,1,3,10,30")
    a = p.parse_args()
    for name in a.names.split(","):
        for seed in map(int, a.seeds.split(",")):
            for arch in a.arch.split(","):
                guide(arch, name, seed, [int(x) for x in a.grid.split(",") if x])
