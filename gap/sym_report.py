"""Aggregate *paired training seeds*. Units here are percentage points."""
import numpy as np
import pandas as pd
from scipy.stats import t

from pilot import RESULTS


def interval(x):
    x = np.asarray(x, dtype=float)
    mean = x.mean()
    half = (np.nan if len(x) < 2 else t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(n_seeds=len(x), mean=mean, lo=mean-half, hi=mean+half)


def summarize(groups, keys, fields):
    rows = []
    for levels, df in groups.groupby(keys, sort=False):
        for var in fields:
            values = df[var].dropna()
            if len(values):
                assert not df.loc[values.index, "seed"].duplicated().any()
                rows.append({**dict(zip(keys, levels)), "metric": var, **interval(values)})
    return pd.DataFrame(rows)


def controls():
    rows = []
    table = pd.read_csv(RESULTS / "pilot_controls.csv")
    for col in ("valid", "middle", "roll_valid", "roll_middle"):
        table[col] *= 100/table.n
    fields = ["valid", "middle", "roll_valid", "roll_middle"]
    for f in sorted((RESULTS/"conflict").glob("*_aug.csv.gz")):
        df = pd.read_csv(f)
        for (arch, seed, lam), sub in df.groupby(["arch", "seed", "lam"]):
            values = {k: sub[k].mean()*100 for k in fields+["aligned_valid", "aligned_middle"]}
            rows.append(dict(arch=arch, seed=seed, mode=f"aug{lam}", task="length",
                             n=len(sub), **values))
    table = pd.concat([table, pd.DataFrame(rows)], ignore_index=True)
    summary = summarize(table, ["task", "arch", "mode"], fields+["aligned_valid", "aligned_middle"])
    summary.to_csv(RESULTS / "symmetry.csv", index=False)
    print("middle % by arm")
    print(summary[summary.metric == "middle"].pivot(index=["task", "arch"], columns="mode",
          values="mean").round(2).to_string())
    positions = table[table.task == "position"].pivot(index="seed", columns=["arch", "mode"],
                                                       values="middle")
    effects = []
    for mode, ctrl in [("2", "u"), ("cg3", "cg0")]:
        e = positions[("torus", mode)]
        a = positions[("coord", mode)]
        ue = positions[("torus", ctrl)]
        ua = positions[("coord", ctrl)]
        for label, diff in [("cyclic_minus_coord", e-a), ("cyclic_guidance_gain", e-ue),
                            ("coord_guidance_gain", a-ua), ("difference_in_gains", e-ue-a+ua)]:
            for part, values in [("all", diff), ("fresh", diff[diff.index > 0])]:
                if len(values.dropna()):
                    effects.append(dict(mode=mode, split=part, contrast=label, **interval(values.dropna())))
    comparisons = pd.DataFrame(effects)
    comparisons.to_csv(RESULTS / "symmetry_effects.csv", index=False)
    print(comparisons.round(2).to_string(index=False))


def band():
    tables = [pd.read_csv(f) for f in sorted((RESULTS/"conflict").glob("*_band.csv.gz"))]
    if not tables:
        return
    df = pd.concat(tables)
    tab = df.groupby(["task", "seed", "mode"]).agg(n=("middle","size"), valid=("valid","sum"),
                                                    middle=("middle","sum")).reset_index()
    tab.to_csv(RESULTS / "timing_check.csv", index=False)
    print(tab.to_string(index=False))


if __name__ == "__main__":
    controls()
    band()
