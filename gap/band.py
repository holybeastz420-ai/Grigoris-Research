"""A held-seed test of the noise interval suggested by the switch grid."""
import argparse

import numpy as np
import pandas as pd

from conflict import score
from fit import sample_path
from pilot import RESULTS, model
from switch import toggle


def test(name, seed):
    m = model("pilot", name, seed)
    tables = []
    for which in ("u", "2", "band", "skip"):
        file = sample_path("pilot", name, seed, which)
        if which in ("band", "skip") and not file.exists():
            np.save(file, toggle(m, which, 1.))
        table = score(np.load(file), name, which)
        tables.append(table.assign(seed=seed, task=name))
        print(name, seed, which, int(table.valid.sum()), int(table.middle.sum()), flush=True)
    pd.concat(tables).to_csv(RESULTS / f"conflict/pilot_{name}_{seed}_band.csv.gz", index=False,
                             compression=dict(method="gzip", mtime=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names")
    p.add_argument("seeds")
    a = p.parse_args()
    for name in a.names.split(","):
        for seed in map(int, a.seeds.split(",")):
            test(name, seed)
