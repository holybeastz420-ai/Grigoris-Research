"""Post-trace intervention, same noise. Toggle the pilot guidance by noise level."""

import numpy as np
import pandas as pd
import torch

from conflict import score
from fit import sample_path
from pilot import RESULTS, model, net


def toggle(m, where, threshold):
    native = net.den
    cache = None

    def intervene(n, x, s, c):
        nonlocal cache
        sigma = float(s[0])
        if where in ("band", "skip"):
            on = (where == "band") == (.5 < sigma <= 2.)
        else:
            on = (where == "high") == (sigma > threshold)
        if on:
            return native(n, x, s, c)
        # Setting all three outputs equal makes w=2 exactly unconditional.
        if cache is None:
            cache = native(n, x, s, torch.full_like(c, 2))
        d = cache
        if int(c[0]) == 2:
            cache = None
        return d

    net.den = intervene
    try:
        return net.sample(m, 160, 2., seed=1)
    finally:
        net.den = native


def main():
    m = model("pilot", "position", 0)
    tables = []
    def add(x, label):
        df = score(x, "position", label)
        tables.append(df)
        print(label, len(df), int(df.valid.sum()), int(df.middle.sum()), int((df.pieces == 0).sum()),
              round(float(df.peak.median()), 3), flush=True)

    print("policy n valid middle undetected median_peak", flush=True)
    for w in ("u", "1", "1.5", "2", "3", "5"):
        out = sample_path("pilot", "position", 0, w)
        if not out.exists():
            np.save(out, net.sample(m, 160, float(w), seed=1))
        add(np.load(out), w)
    for threshold in (2., 1., .5):
        for where in ("high", "low"):
            label = f"{where}{threshold}"
            out = sample_path("pilot", "position", 0, label)
            if not out.exists():
                np.save(out, toggle(m, where, threshold))
            add(np.load(out), label)
    pd.concat(tables).to_csv(RESULTS / "conflict/pilot_position_0_switch.csv.gz", index=False,
                             compression=dict(method="gzip", mtime=0))


if __name__ == "__main__":
    main()
