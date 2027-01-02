"""Compact screen of the fixed primary controls, no sample selection."""
import argparse
import numpy as np
from conflict import score
from fit import sample_path


def peek(arch, seed):
    for name in ("position", "length"):
        for w in ("2", "c0", "c1", "u", "cg0", "cg3"):
            path = sample_path(arch, name, seed, w)
            if not path.exists():
                continue
            df = score(np.load(path), name, w)
            cols = ["valid", "middle", "left", "right", "circle", "mid", "core", "roll_valid", "roll_middle"]
            print(name, w, {k: int(df[k].sum()) for k in cols if k in df}, end=" ")
            if "pieces" in df:
                print("blank", int((df.pieces == 0).sum()), "multiple", int((df.pieces > 1).sum()),
                      "median peak", round(df.peak.median(), 3))
            else:
                print()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arch")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    peek(a.arch, a.seed)
