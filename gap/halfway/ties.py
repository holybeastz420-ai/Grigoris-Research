"""Post-generation test of whether actual outputs are close to classifier ties."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from halfway.batch import tasks
from halfway.controls import csv
from halfway.learn import models
from halfway.protocol import (ARMS, N, RESULTS, SEEDS, base, classifiers, draw_groups,
                              draws, net)

LEVEL = .1
REPLICATES = 6
TOLERANCE = .10
ID = ["method", "task", "seed", "arm", "cid", "sample"]
COLUMNS = ["deviation", "near_share", "balance", "reward", "rejection"]
MEASURES = ["strict", "shift", "strict_counted", "shift_counted", "no_detection",
            "wrong_count", "extra_count", "two_instead_of_one", "too_few_visible",
            "mixed_evidence", "short_evidence"]


def attributes(logits, damage, full):
    lp = F.log_softmax(logits[:, :2], dim=1)
    deviation = (lp[:, 0].exp()-.5).abs()
    balance = lp.sum(1)
    if damage:
        lp3 = F.log_softmax(logits[:, :3], dim=1)
        rejection = lp3[:, 2].exp()
        reward = lp3[:, :2].sum(1) if full else balance
    else:
        assert not full
        rejection = torch.zeros_like(deviation)
        reward = balance
    return torch.stack([deviation, (deviation <= TOLERANCE).float(), balance,
                        reward, rejection], dim=1)


def images(method, task, seed, arm, cid):
    if method == "pilot":
        raw = draws(method, task, seed, arm, cid)
        return torch.from_numpy(raw)[:, None]
    arr = np.load(base(method, task, seed)/f"{arm}_{cid}.npz")["x"]
    assert arr.dtype == np.uint8 and arr.shape == (N, 16, 16, 3)
    return (torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().float()/127.5)-1


@torch.no_grad()
def assess(img, noise, heads, diff, arm):
    damage = arm in ("renorm", "reject")
    x = img.repeat(REPLICATES, 1, 1, 1)
    assert noise.shape == x.shape
    if diff is None:
        y = (x+LEVEL*noise)/(LEVEL**2+net.SD**2)**.5
        t = float(np.log(LEVEL))/4
        actual = LEVEL
    else:
        levels = np.sqrt((1/diff.alphas_cumprod-1)/3)
        i = int(abs(levels-LEVEL).argmin())
        actual = levels[i]
        t = int(diff.timestep_map[i])
        y = diff.q_sample(x, torch.full((len(x),), i), noise=noise)
    out = []
    for batch in y.split(40):
        steps = torch.full((len(batch),), t)
        out.append(sum(attributes(m(batch, steps), damage, arm == "reject")
                       for m in heads)/len(heads))
    m = torch.cat(out).reshape(REPLICATES, N, len(COLUMNS)).mean(dim=0).numpy()
    assert np.isfinite(m).all() and (m[:, 0] <= .5).all()
    assert (m[:, 2] <= -np.log(4)+1e-5).all() and (m[:, 3] <= m[:, 2]+1.e-5).all()
    tab = pd.DataFrame(m, columns=COLUMNS)
    if not damage:
        tab["rejection"] = np.nan
    tab["near"] = tab.deviation <= TOLERANCE
    tab["fifth"] = tab.deviation.rank(method="first") <= N//5
    tab["effective_sigma"] = actual
    return tab


def measure(method, task, seed):
    out = base(method, task, seed)/"ties.csv.gz"
    if out.exists():
        return
    _, nets, diff = models(method, task, seed)
    rng = torch.Generator().manual_seed(51000+seed)
    noise = torch.randn(REPLICATES*N, 1 if diff is None else 3, 16, 16, generator=rng)
    rows = []
    for arm in ARMS:
        group = nets["reject" if arm in ("renorm", "reject") else "binary"]
        for cid in draw_groups(method, seed, arm):
            heads = group if cid == -1 else [group[classifiers(seed).index(cid)]]
            x = images(method, task, seed, arm, cid)
            values = assess(x, noise, heads, diff, arm)
            rows.append(values.assign(method=method, task=task, seed=seed, arm=arm, cid=cid,
                                      sample=np.arange(N)))
    csv(pd.concat(rows), out)
    print("Final-image balance", method, task, seed, flush=True)


def read(stage):
    pairs = []
    for method, task in tasks(stage):
        for seed in SEEDS:
            folder = base(method, task, seed)
            f = pd.read_csv(folder/"scores.csv.gz")
            vals = pd.read_csv(folder/"ties.csv.gz")
            assert len(f) == len(vals) == N*(4 if method == "pilot" else 10)
            joined = f.merge(vals, on=ID, validate="1:1")
            assert len(joined) == len(f)
            assert joined.groupby(["arm", "cid"]).fifth.sum().eq(N//5).all()
            pairs.append(joined)
    f = pd.concat(pairs)
    metrics = list(MEASURES)
    if stage == "dev":
        phys = pd.read_csv(RESULTS/stage/"physical_detail.csv.gz")
        tab = f.merge(phys, on=ID, validate="1:1")
        assert len(tab) == len(f)
        f = tab
        metrics += ["strict_unflagged", "shift_unflagged", "wide", "wide_and_mixed"]
    return f, metrics


def aggregate(f, metrics, by):
    all_rows = []
    for key, group in f.groupby(by):
        groups = {"all": group, "near": group[group.near], "fifth": group[group.fifth]}
        for label, g in groups.items():
            row = dict(zip(by, key, strict=True))
            row.update(set=label, n=len(g), total=len(group), max_deviation=g.deviation.max())
            row.update(g[COLUMNS].mean().to_dict())
            row.update(g[metrics].sum().astype(int).to_dict())
            all_rows.append(row)
    return pd.DataFrame(all_rows)


def summarize(stage):
    f, metrics = read(stage)
    for by, suffix in [(ID[:5], "_detail"), (ID[:4], "_seeds"),
                       (["method", "task", "arm"], "")]:
        tab = aggregate(f, metrics, by)
        csv(tab, RESULTS/stage/f"ties{suffix}.csv")
    print(tab[(tab.arm == "binary") & (tab.set == "near")][
        ["method", "task", "n", "total", "strict", "shift", "no_detection", "extra_count"]]
          .to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["dev", "holdout"])
    summarize(p.parse_args().stage)
