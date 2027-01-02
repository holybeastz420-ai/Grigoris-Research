"""Summarize one frozen DDPM across classifier fits. All proportions per draw."""
import argparse

import numpy as np
import pandas as pd

from source import ROOT
from dots import summary

DIR = ROOT / "gap/results"
SOURCE = DIR / "source_samples"


def source_counts(field, n):
    tables = []
    for seed in range(-1, 10):
        key = f"ddpm0_{field}_c{seed}"
        file = SOURCE / f"{key}.csv.gz"
        if not file.exists():
            continue
        df = pd.read_csv(file).iloc[:n]
        assert len(df) == n and np.array_equal(df["index"], np.arange(n))
        tables.append(dict(classifier=seed, field=field, **summary(df),
                           low=int(df.mid25.sum()), high=int(df.mid75.sum()),
                           single_clean=int((df.template & df.circle).sum())))
    tab = pd.DataFrame(tables)
    if len(tab):
        tab.to_csv(DIR / f"source_{field}_n{n}.csv", index=False)
        print(tab.to_string(index=False))
        g = tab[tab.classifier >= 0]
        if len(g):
            rates = g.drop(columns=["classifier", "field", "n"]) * 100 / n
            print("guided percentages by classifier", rates.agg(["mean", "std"]).round(2).to_string())
    return tab


def response():
    stat = []
    for fname in sorted(SOURCE.glob("response*.csv")):
        cid = int(fname.name[len("response"):-4])
        r = pd.read_csv(fname)
        for t, rows in r.groupby("t"):
            end = rows.loc[(rows.x < 12) | (rows.x > 51)]
            acc = ((end.right > .5) == (end.x > 31)).mean()
            mid = rows.loc[(rows.x >= 13) & (rows.x <= 50)]
            stat.append(dict(classifier=cid, t=t, endpoint_acc=acc, mean_middle_p=mid.right.mean(),
                             uncertain_fraction=mid.right.between(.25, .75).mean()))
    if stat:
        pd.DataFrame(stat).to_csv(DIR / "source_response.csv", index=False)


def small():
    path = DIR / "conflict"
    data = []
    for f in sorted(path.glob("*.csv.gz")):
        tag = f.name.split(".")[0].split("_")
        if len(tag) != 3:
            continue
        arch, name, seed = tag
        df = pd.read_csv(f)
        for mode, g in df.groupby("mode", sort=False):
            data.append(dict(task=name, arch=arch, seed=seed, mode=mode, n=len(g),
                             **{k: int(g[k].sum()) for k in
                                ("valid", "middle", "left", "right", "circle", "mid", "core",
                                 "tmid", "roll_valid", "roll_middle", "roll_left", "roll_right")
                                if k in g},
                             no_object=int((g.pieces == 0).sum()) if "pieces" in g else None,
                             multiple=int((g.pieces > 1).sum()) if "pieces" in g else None))
    small_table = pd.DataFrame(data)
    small_table.to_csv(DIR / "pilot_controls.csv", index=False)
    print(small_table[small_table["mode"].isin(["u", "2", "cg0", "cg3"])].to_string(index=False))
    shifts = []
    for f in sorted(path.glob("*_shift.csv")):
        arch, name, seed, _ = f.stem.split("_")
        tab = pd.read_csv(f)
        shifts.append(tab.assign(arch=arch, task=name, seed=seed))
    pd.concat(shifts, ignore_index=True).to_csv(DIR / "pilot_shifts.csv", index=False)


def bridge():
    rows = []
    for p in sorted(DIR.glob("bridge_*/samples.csv.gz")):
        for cid, g in pd.read_csv(p).groupby("classifier"):
            rows.append(dict(experiment=p.parent.name, classifier=cid, n=len(g),
                             **{k: int(g[k].sum()) for k in ("middle", "valid", "mid", "core", "circle")
                                if k in g}, channel_var=g.channel_var.mean()))
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(DIR / "bridge.csv", index=False)
        print(table.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--field", default="0.9999")
    a = p.parse_args()
    source_counts(a.field, a.n)
    response()
    small()
    bridge()
