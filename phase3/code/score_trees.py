"""Score the held-out curves using only the thresholds fixed in 04-protocol.md."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS, write_table
from intervals import interval
from trees import FORECAST, SETTINGS

GROUP = ["d", "gate", "tree", "regime"]


def crossing(t, delta, early):
    """First linearly interpolated upward zero after early with no later negatives."""
    negatives = np.flatnonzero((t >= early) & (delta < 0))
    if not len(negatives) or negatives[-1] == len(t)-1:
        return np.nan
    i = negatives[-1]
    return t[i] - delta[i]*(t[i+1]-t[i])/(delta[i+1]-delta[i])


def endpoint_stats(early, late):
    e, el, eu, _ = interval(early)
    f, fl, fu, _ = interval(late)
    return dict(early=e, early_lo=el, early_hi=eu, late=f, late_lo=fl, late_hi=fu)


def score(out):
    fits = pd.read_csv(out / "tree_fits.csv")
    if not (fits.status == "ok").all():
        raise ValueError("Report and inspect failed fits before scoring")
    traces = pd.read_csv(out / "tree_traces.csv.gz")
    # Descriptive diagnostic after scoring was designed. No new training or selection.
    times = pd.DataFrame([dict(d=d, gate=g, early=int(f["early"]), late=int(f["late"]))
                          for (d, g), f in FORECAST.items()])
    diagnostic = traces.merge(times, validate="many_to_one", on=["d", "gate"])
    endpoints = []
    cols = ["train", "test", "align", "read_rms_change"]
    for label in ["early", "late"]:
        z = diagnostic[diagnostic.step == diagnostic[label]]
        assert len(z) == len(fits)
        levels = z.groupby(["regime", "variant"])[cols].mean().reset_index()
        levels["endpoint"] = label
        endpoints.append(levels)
    pd.concat(endpoints).to_csv(out / "tree_endpoints.csv", index=False)
    contrasts, cells, graph_scores, total = [], [], [], []
    for group, data in traces.groupby(GROUP):
        d, gate, tree, regime = group
        plan = FORECAST[d, gate]
        goal, first, last = float(plan["cross"]), int(plan["early"]), int(plan["late"])
        block = data.pivot(index=["seed", "step"], columns="variant", values="test")
        for rate, hi in [("normalized", "high"), ("common", "common_high")]:
            key = dict(d=d, gate=gate, tree=tree, regime=regime, rate=rate)
            deltas = (block[hi] - block.low).unstack()
            assert deltas.notna().all().all() and list(deltas.index) == SETTINGS["seeds"]
            a, b = deltas[first], deltas[last]
            both = (a < 0) & (b > 0)
            for seed in deltas.index:
                contrasts.append(dict(**key, seed=seed, early=a[seed], late=b[seed],
                                      sign_match=int(both[seed])))
            time = crossing(deltas.columns.to_numpy(), deltas.mean(axis=0).to_numpy(), first)
            error = abs(time-goal)/goal if rate == "normalized" else np.nan
            reverse = int(a.mean() < 0 and b.mean() > 0 and both.sum() >= 4)
            cells.append(dict(**key, **endpoint_stats(a, b), signs=int(both.sum()),
                              reverse=reverse, forecast=goal if rate=="normalized" else np.nan,
                              crossing=time, relative_error=error,
                              timed=int(reverse and error <= .25) if rate=="normalized" else None))
    contrasts_df = pd.DataFrame(contrasts)
    cells_df = pd.DataFrame(cells)
    for (regime, rate), group in cells_df.groupby(["regime", "rate"]):
        s = contrasts_df[(contrasts_df.regime == regime) & (contrasts_df.rate == rate)]
        u = s.groupby("seed")[["early", "late"]].mean()
        assert (s.groupby("seed").size() == 12).all()
        stats = endpoint_stats(u.early, u.late)
        success = group[group.reverse == 1]
        coverage = len(success.gate.unique()) == 3 and len(success.tree.unique()) == 2
        topology = 0
        if rate == "normalized":
            for (d, gate), pair in group.groupby(["d", "gate"]):
                times = pair.set_index("tree").crossing
                t = pair.forecast.iloc[0]
                diff = abs(times.path - times.star)/t
                graph_scores.append(dict(regime=regime, d=d, gate=gate, path=times.path,
                                         star=times.star, forecast=t, rel_gap=diff,
                                         close=int(diff <= .25)))
                topology += int(diff <= .25)
        total.append(dict(regime=regime, rate=rate, **stats, reversals=len(success),
                          coverage=int(coverage),
                          timed=int(group.timed.sum()) if rate=="normalized" else None,
                          topology=topology if rate=="normalized" else None))
    for key, rec in [("seeds", contrasts), ("cells", cells), ("topology", graph_scores),
                     ("aggregate", total)]:
        write_table(out / f"tree_{key}.csv", rec)
    for regime in SETTINGS["regimes"]:
        row, = [z for z in total if z["regime"] == regime and z["rate"] == "normalized"]
        control, = [z for z in total if z["regime"] == regime and z["rate"] == "common"]
        passed = (row["reversals"] >= 9 and row["coverage"] and control["reversals"] <= 3
                  and row["early_hi"] < 0 and row["late_lo"] > 0)
        timed = passed and row["timed"] >= 9 and row["topology"] >= 4
        print(regime, "reversal pass", bool(passed), "timing pass", bool(timed))
    print(pd.DataFrame(total).round(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULTS)
    score(p.parse_args().out)
