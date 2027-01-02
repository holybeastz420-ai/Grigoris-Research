"""Verify the complete design and summarize by independent end-to-end seed."""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import t

from halfway.batch import tasks
from halfway.controls import csv
from halfway.measure import FAILURES
from halfway.protocol import ARMS, N, RESULTS, SEEDS, base, draw_groups

ID = ["method", "task", "seed"]
PAIRS = [("reject", "binary"), ("reject", "renorm"), ("renorm", "binary"),
         ("binary", "unguided")]
SHAPE = ["strict", "shift", "strict_counted", "shift_counted", "strict_valid", "shift_valid"]
METRICS = SHAPE+["no_detection", "wrong_count", "extra_count", "two_instead_of_one",
                 "too_few_visible", "mixed_evidence", "short_evidence",
                 "strict_only", "shift_only", "strict_mix_fail", "shift_mix_fail"]


def interval(values):
    x = np.array(values, dtype=float)
    assert x.shape == (3,) and np.isfinite(x).all()
    half = t.ppf(.975, 2)*np.std(x, ddof=1)/np.sqrt(3)
    return dict(seed0=x[0], seed1=x[1], seed2=x[2],
                mean=x.mean(), lo=x.mean()-half, hi=x.mean()+half)


def read(stage, *, with_probes):
    frames, damaged, probes = [], [], []
    for method, task in tasks(stage):
        for seed in SEEDS:
            folder = base(method, task, seed)
            f = pd.read_csv(folder/"scores.csv.gz")
            assert len(f) == N*(4 if method == "pilot" else 10)
            for col, val in zip(ID, [method, task, seed], strict=True):
                assert f[col].eq(val).all()
            assert set(f.arm) == set(ARMS)
            for arm, tab in f.groupby("arm"):
                assert sorted(tab.cid.unique()) == draw_groups(method, seed, arm)
                for _, g in tab.groupby("cid"):
                    assert np.array_equal(np.sort(g["sample"]), np.arange(N))
            frames.append(f)
            d = pd.read_csv(folder/"damaged.csv.gz")
            assert len(d) == (15000 if method == "pilot" else 18000)
            damaged.append(d.assign(method=method, task=task, seed=seed))
            if with_probes:
                p = pd.read_csv(folder/"probe.csv")
                assert len(p) == (32 if method == "pilot" else 96)
                probes.append(p)
    f = pd.concat(frames, ignore_index=True)
    f["strict_only"] = f.strict & ~f["shift"]
    f["shift_only"] = ~f.strict & f["shift"]
    for prefix in ("strict", "shift"):
        assert f[prefix].equals(f[prefix+"_case"] == "middle")
        f[prefix+"_mix_fail"] = ~f[prefix] & f.mixed_evidence
    d = pd.concat(damaged, ignore_index=True)
    d["exact"] = d["strict"] & (d.strict_err.abs() <= 1e-6)
    d["exact_shift"] = d["shift"] & (d.shift_err.abs() <= 1e-6)
    p = pd.concat(probes, ignore_index=True) if probes else None
    return f, d, p


def comparisons(f, dest):
    # Each guided source classifier contributes exactly N rows to a seed.
    by = 100*f.groupby(ID+["arm"])[METRICS].mean()
    csv(by.reset_index(), dest/"seed_percent.csv")
    counts = f.groupby(ID+["arm", "cid"])[METRICS].sum()
    counts["n"] = N
    csv(counts.reset_index(), dest/"counts.csv")
    main, delta = [], []
    for (method, task), g in by.reset_index().groupby(["method", "task"]):
        for metric in METRICS:
            values = g.pivot(index="seed", columns="arm", values=metric).sort_index()
            assert tuple(values.index) == SEEDS
            tags = dict(method=method, task=task, metric=metric)
            for arm in ARMS:
                main.append(dict(**tags, arm=arm, **interval(values[arm])))
            for positive, negative in PAIRS:
                diff = values[positive]-values[negative]
                delta.append(dict(**tags, contrast=positive+"-"+negative,
                                  positive_seeds=int((diff > 0).sum()), **interval(diff)))
    summary, changes = pd.DataFrame(main), pd.DataFrame(delta)
    csv(summary, dest/"rates.csv")
    csv(changes, dest/"paired.csv")
    return summary, changes


def failures(f, dest):
    splits, transitions = [], []
    for prefix in ("strict", "shift"):
        key = prefix+"_case"
        by = (f.groupby(ID+["arm", key]).size().unstack(fill_value=0)
              .reindex(columns=FAILURES, fill_value=0))
        by["n"] = by.sum(axis=1)
        splits.append(by.reset_index().assign(judge=prefix))
        tab = f.loc[f.arm != "unguided"].pivot(index=ID+["cid", "sample"], columns="arm",
                                               values=key).reset_index()
        assert not tab.isna().any().any()
        for a in ("binary", "renorm"):
            trans = tab.groupby(ID+[a, "reject"]).size().reset_index(name="n")
            transitions.append(trans.rename(columns={a: "before", "reject": "after"})
                               .assign(judge=prefix, reference=a))
    csv(pd.concat(splits), dest/"outcomes.csv")
    csv(pd.concat(transitions), dest/"transitions.csv")
    if (f.task == "orientation").any():
        rot = f[f.task == "orientation"].copy()
        rot["length_when_bar"] = rot.free_length.where(rot.free_valid.eq(True))
        g = rot.groupby(ID+["arm"])
        bars = g.agg(n=("sample", "size"), clean=("free_valid", "sum"),
                     tilted_and_clean=("free_tilted", "sum"), median_length=("length_when_bar", "median"),
                     mixed=("mixed_evidence", "sum"), short=("short_evidence", "sum"))
        csv(bars.reset_index(), dest/"rotation.csv")


def calibration(stage, dest):
    controls = []
    for m, task in tasks(stage):
        if m == "pilot":
            controls.append(pd.read_csv(dest/"calibration"/f"{task}.csv.gz"))
    g = pd.concat(controls).groupby(["task", "test"])
    tab = g[SHAPE+["mixed_evidence", "wrong_count"]].sum()
    tab["n"] = g.size()
    csv(tab.reset_index(), dest/"controls.csv")


def damage(d, dest):
    fields = SHAPE[:2]+["exact", "exact_shift", "unchanged"]
    if "analytic_middle" in d:
        fields.append("analytic_middle")
    for keys, file in [(ID+["cid", "kind"], "damage_detail.csv"),
                       (["method", "task", "kind"], "damage.csv")]:
        g = d.groupby(keys)
        count = g[fields].sum(min_count=1)
        count["n"] = g.size()
        csv(count.reset_index(), dest/file)


def probes(p, dest):
    csv(p, dest/"rewards_by_classifier.csv")
    keys = ["method", "task", "sigma", "case"]
    data = ["reward", "imbalance", "p_reject", "balance_reward", "effective_sigma"]
    table = p.groupby(keys+["seed"])[data].mean().groupby(keys).mean()
    csv(table.reset_index(), dest/"rewards.csv")


def replication(summary, changes, dest):
    reference = dict(position=(0, 17), orientation=(1, 1), length=(84, 95))
    rows = []
    for task, targets in reference.items():
        for arm, target in zip(("binary", "reject"), targets, strict=True):
            row = summary[(summary.task == task) & (summary.method == "pilot") &
                          (summary.metric == "strict") & (summary.arm == arm)].iloc[0]
            rows.append(dict(task=task, arm=arm, supplied=target, actual=row.seed0,
                             difference=row.seed0-target, within_5=abs(row.seed0-target) <= 5))
    csv(pd.DataFrame(rows), dest/"replication.csv")
    rows = []
    for method in ("pilot", "source"):
        for metric in ("strict", "shift"):
            s = summary[(summary.method == method) & (summary.metric == metric) &
                        (summary.arm == "reject")].set_index("task")
            c = changes[(changes.method == method) & (changes.metric == metric)]
            for name in ("position", "orientation", "length"):
                a = c[(c.task == name) & (c.contrast == "reject-binary")].iloc[0]
                b = c[(c.task == name) & (c.contrast == "reject-renorm")].iloc[0]
                rate = s.loc[name, "mean"]
                control = s.loc["length", "mean"] >= 70
                gain = (a["mean"] >= 10-1.e-12 and a.positive_seeds >= 2)
                explicit = (b["mean"] >= 10-1.e-12 and b.positive_seeds >= 2)
                rows.append(dict(method=method, task=name, metric=metric, reject_rate=rate,
                                 gain=a["mean"], gain_seeds=a.positive_seeds,
                                 length_control=control, useful_gain=gain, explicit=b["mean"],
                                 explicit_seeds=b.positive_seeds, useful_explicit=explicit,
                                 position_rescue=(name == "position" and rate >= 20 and
                                                  gain and control) if name == "position" else None))
    csv(pd.DataFrame(rows), dest/"criteria.csv")


def run(stage):
    dest = RESULTS/stage
    f, d, p = read(stage, with_probes=stage == "dev")
    summary, changes = comparisons(f, dest)
    failures(f, dest)
    calibration(stage, dest)
    damage(d, dest)
    if p is not None:
        probes(p, dest)
        replication(summary, changes, dest)
    print("Scored draws", len(f), "damage examples", len(d))
    main = summary[summary.metric.isin(["strict", "shift"])]
    print(main.pivot(index=["method", "task", "metric"], columns="arm", values="mean")
          .round(1).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["dev", "holdout"])
    run(parser.parse_args().stage)
