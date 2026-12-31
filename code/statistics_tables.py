"""Prespecified seed-level summaries. No aggregation across dimensions or widths."""
from collections import defaultdict
from functools import lru_cache

import numpy as np
from scipy.stats import binomtest

from core import CONFIG, SEEDS, confidence, read_rows, write_rows
from verify import numbers, require

C = CONFIG["training"]


def groups(rows, keys):
    indexed = defaultdict(list)
    for row in rows:
        indexed[tuple(row[k] for k in keys)].append(row)
    for key, group in indexed.items():
        group.sort(key=lambda r: int(r["seed"]))
        require([int(r["seed"]) for r in group] == SEEDS, f"seeds for {key}")
    return indexed


def add_interval(out, name, column):
    mid, lo, hi = confidence(column)
    out.update({name: mid, name+"_lo": lo, name+"_hi": hi})


@lru_cache(maxsize=None)
def sign_p(positive, nonzero):
    return 1. if not nonzero else binomtest(positive, nonzero).pvalue


def contrast(out, a, b, fields):
    """Positive differences favor b (smaller is better). Exact ties contribute no sign."""
    require([r["seed"] for r in a] == [r["seed"] for r in b], "unpaired comparison")
    for key in fields:
        first, second = numbers(a, key), numbers(b, key)
        delta = first - second
        wins = int(sum(delta > 0))
        out.update({key+"_a": first.mean(), key+"_b": second.mean()})
        add_interval(out, key+"_gap", delta)
        out[key+"_wins"] = wins
        out[key+"_sign_p"] = sign_p(wins, int(sum(delta != 0)))
    return out


def decision(result, key):
    if not result["both_fit"]:
        return "nonfit"
    gap, lo = result[key+"_gap"], result[key+"_gap_lo"]
    if gap >= C["minimum_difference"] and lo > 0.:
        return "supported"
    if gap < 0.:
        return "reversed_mean"
    return "inconclusive"


def summarize_fits(out):
    samples = read_rows(out/"fits.csv")
    keys = ("condition", "start", "d", "width", "model")
    index = groups(samples, keys)
    summaries, gaps = [], []
    fields = ("train", "raw", "even", "odd", "steps", "max_abs", "max_even",
              "initial_rms", "parameter_change", "gram_change", "tangent_train",
              "tangent_raw", "tangent_even", "tangent_odd", "distance_tangent",
              "pop_raw", "pop_even", "pop_odd", "distance_pop")
    for key, sample in index.items():
        entry = dict(zip(keys, key))
        entry.update(parameters=sample[0]["parameters"], seeds=len(sample),
                     fits=int(numbers(sample, "fit").sum()),
                     capped=sum(r["status"] == "cap" for r in sample))
        for metric in fields:
            if sample[0][metric] != "":
                add_interval(entry, metric, numbers(sample, metric))
            else:
                entry.update({metric: "", metric+"_lo": "", metric+"_hi": ""})
        summaries.append(entry)
    for (cond, start, d, width, model), a in index.items():
        if model != "I":
            continue
        ref = "main" if cond == "near" else "half" if cond == "equal" else cond
        pairs = [(cond, index[(ref, start, d, width, "S")])]
        if cond == "main" and start == "ordinary" and int(width) == C["control_width"]:
            large = str(round(int(width)*(2*int(d)+1)/(int(d)+1)))
            pairs.append(("budget", index[("budget", start, d, large, "S")]))
        for name, b in pairs:
            paired = int(sum(int(l["fit"]) and int(r["fit"]) for l, r in zip(a, b)))
            gap = dict(condition=name, start=start, d=d, width_I=width, width_S=b[0]["width"],
                       a_condition=a[0]["condition"], b_condition=b[0]["condition"],
                       fitted_pairs=paired, both_fit=int(paired == len(SEEDS)))
            contrast(gap, a, b, ("raw", "even", "odd"))
            for k in ("raw", "even"):
                gap[k+"_decision"] = decision(gap, k) if name != "equal" else "identity_check"
            gaps.append(gap)
    write_rows(out/"fit_summary.csv", summaries)
    write_rows(out/"paired_gaps.csv", gaps)


def summarize_support(out):
    samples = read_rows(out/"support.csv")
    index = groups(samples, ("domain", "model"))
    summaries = []
    for (domain, model), sample in index.items():
        entry = dict(domain=domain, model=model, seeds=len(SEEDS))
        for metric in ("train", "r1_raw", "r1_even", "r1_odd", "r2_raw", "r2_even", "r2_odd",
                       "r2_inside", "r2_outside"):
            add_interval(entry, metric, numbers(sample, metric))
        summaries.append(entry)
    write_rows(out/"support_summary.csv", summaries)
    comparisons = [(("quadrant", "I"), ("disk", "I")), (("disk", "MLP"), ("disk", "I")),
                   (("disk", "I"), ("disk", "S")), (("quadrant", "I"), ("quadrant", "S")),
                   (("quadrant", "S"), ("disk", "S"))]
    diffs = [contrast(dict(a="/".join(a), b="/".join(b)), index[a], index[b],
                      ("r2_raw", "r2_even", "r2_odd")) for a, b in comparisons]
    write_rows(out/"support_gaps.csv", diffs)


def run(out):
    summarize_fits(out)
    summarize_support(out)
