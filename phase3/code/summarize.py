"""Produce all prespecified comparisons from the unaggregated training runs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS, write_table
from data import CFG
from intervals import gain_interval, holm, interval


def paired(fits, metric, arm, task):
    a, b = CFG["contrast"]
    low_arm = "primary" if arm == "calibrated" else arm
    low = fits[(fits.arm == low_arm) & (fits.start == a)]
    high = fits[(fits.arm == arm) & (fits.start == b)]
    def wide(table):
        return table[table.task == task].pivot(index="seed", columns="gate", values=metric)
    lo, hi = wide(low), wide(high)
    ratios = np.log(hi / lo)
    return lo, hi, ratios


def contrasts(fits, out):
    rows, seed_rows = [], []
    for arm in ["primary", "calibrated", "ordinary", "adam", "frozen", "wide"]:
        for task in CFG["tasks"]:
            for metric in ["auc", "relative_test", "half_test"]:
                low, high, log_ratio = paired(fits, metric, arm, task)
                for gate in ["pooled", *CFG["gates"]]:
                    if gate == "pooled":
                        # Require all three paired gate contrasts to form a seed.
                        r = log_ratio.dropna().mean(axis=1)
                    else:
                        r = log_ratio[gate].dropna()
                    g = gain_interval(r)
                    n = len(r)
                    key = dict(arm=arm, task=task, gate=gate, metric=metric)
                    sign = np.sign(g["gain"])
                    agreeing = int((np.sign(-r) == sign).sum())
                    gate_agreement = int((np.sign(-log_ratio.mean()) == sign).sum())
                    mag = 5. if metric == "auc" else 3.
                    passes = (abs(g["gain"]) >= mag and (g["lo"] > 0 or g["hi"] < 0)
                              and n == 5 and agreeing >= 4 and (gate != "pooled" or gate_agreement >= 2))
                    rows.append(dict(**key, n=n, **g, agreeing_seeds=agreeing,
                                     agreeing_gates=gate_agreement if gate == "pooled" else None,
                                     passes=int(passes)))
                    for seed, value in r.items():
                        seed_rows.append(dict(**key, seed=seed, log_ratio=value,
                                              gain=-100*np.expm1(value)))
    results = pd.DataFrame(rows)
    which = ((results.arm == "primary") & (results.metric == "relative_test")
             & (results.gate == "pooled"))
    results.loc[which, "p_holm"] = holm(results.loc[which, "p"])
    results.to_csv(out / "contrasts.csv", index=False)
    write_table(out / "contrast_seeds.csv", seed_rows)

    def agrees(g, h):
        return int(np.sign(g) == np.sign(h) and abs(h) >= 1.5)

    decisions = []
    for task in CFG["tasks"]:
        test = results[(results.task == task) & (results.gate == "pooled")
                       & (results.metric == "relative_test")].set_index("arm")
        main = test.loc["primary"]
        checks = {arm: agrees(main.gain, test.loc[arm].gain)
                  for arm in ["calibrated", "ordinary", "adam"]}
        _, _, r = paired(fits, "relative_test", "primary", task)
        gates = [g for g in CFG["gates"] if np.sign(-r[g].mean()) == np.sign(main.gain)]
        decisions.append(dict(task=task, main=int(main.passes), **checks,
                              gates=" ".join(gates),
                              sustained=int(main.passes and checks["calibrated"]
                                            and (checks["ordinary"] or checks["adam"]))))
    write_table(out / "decisions.csv", decisions)
    print(results[(results.arm == "primary") & (results.gate == "pooled")][
        ["task", "metric", "n", "gain", "lo", "hi", "p_holm", "passes"]].round(3).to_string(index=False))
    print("Sustained task screens", sum(d["sustained"] for d in decisions))


def levels(fits, out):
    rows, drift, absolute = [], [], []
    for (task, gate, arm, start), df in fits.groupby(["task", "gate", "arm", "start"]):
        row = dict(task=task, gate=gate, arm=arm, start=start, n=len(df),
                   crossed=(df.half >= 0).sum(), median_half=(df.half[df.half >= 0].median() if (df.half >= 0).any() else np.nan))
        for col in ["train0", "train", "test", "relative_test", "auc", "half_test", "even", "odd",
                    "accuracy", "align0", "align", "weighted", "excess", "feature_energy0"]:
            if df[col].notna().any():
                mean, lo, hi, _ = interval(df[col])
                row[col] = mean
                row[col + "_lo"] = lo
                row[col + "_hi"] = hi
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "levels.csv", index=False)
    for (task, gate), df in fits[fits.start == "iid"].groupby(["task", "gate"]):
        real = df[df.arm == "primary"].set_index("seed").sort_index()
        null = df[df.arm == "shuffle"].set_index("seed").sort_index()
        u, v = real.excess - real.excess0, null.excess - null.excess0
        assert np.allclose(real.align0, null.align0)
        avg, lo, hi, p = interval(u - v)
        drift.append(dict(task=task, gate=gate, n=len(u), initial=real.align0.mean(),
                          final=real["align"].mean(), weighted=real.weighted.mean(),
                          shuffled_final=null["align"].mean(), drift=u.mean(),
                          shuffled_drift=v.mean(), contrast=avg, lo=lo, hi=hi, p=p,
                          passes=int(u.mean() >= .01 and lo > 0)))
    for row, adj in zip(drift, holm([r["p"] for r in drift])):
        row["p_holm_exploratory"] = adj
    write_table(out / "drift.csv", drift)
    for arm in ["primary", "calibrated", "ordinary", "adam", "frozen", "wide"]:
        for gate in CFG["gates"]:
            low, high, _ = paired(fits, "accuracy", arm, "digits")
            delta = 100*(high[gate] - low[gate])
            m, lo, hi, p = interval(delta)
            absolute.append(dict(arm=arm, gate=gate, low=low[gate].mean(), high=high[gate].mean(),
                                 delta_pp=m, lo=lo, hi=hi, p=p))
    write_table(out / "digits_accuracy.csv", absolute)


def main(out):
    fits = pd.read_csv(out / "fits.csv", dtype={"start": str})
    if not (fits.status == "ok").all():
        raise ArithmeticError("Check failures before interpreting estimates")
    contrasts(fits, out)
    levels(fits, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    main(parser.parse_args().out)
