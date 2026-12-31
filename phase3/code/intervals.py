"""Paired inference. The seed, never a neuron or checkpoint, is the sampling unit."""
import numpy as np
from scipy import stats


def interval(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = x.mean() if n else np.nan
    if n < 2:
        return mean, np.nan, np.nan, np.nan
    se = x.std(ddof=1) / np.sqrt(n)
    width = se * stats.t.ppf(.975, df=n-1)
    p = 2 * stats.t.sf(abs(mean) / se, n-1) if se else float(mean == 0)
    return mean, mean-width, mean+width, p


def holm(pvalues):
    p = np.asarray(pvalues)
    order = np.argsort(p)
    adjusted = np.empty_like(p, dtype=float)
    adjusted[order] = np.minimum(1, np.maximum.accumulate((len(p)-np.arange(len(p))) * p[order]))
    return adjusted


def gain_interval(log_ratio):
    mean, lo, hi, p = interval(log_ratio)
    # Gain is decreasing in log(high / low), so the CI endpoints swap.
    pct = -100 * np.expm1([mean, hi, lo])
    return dict(gain=pct[0], lo=pct[1], hi=pct[2], p=p)
