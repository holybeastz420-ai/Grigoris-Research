"""Check archived factorial cells and tabulate conditional effects. No model calls."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "results"


def check(folder, weights):
    keys = ["denoiser", "classifier", "weight"]
    tab = pd.read_csv(ROOT / folder / "summary.csv").set_index(keys)
    assert len(tab) == 4 + 5*len(weights)
    assert set(tab.index.get_level_values("weight")) == {0, *weights}
    for task in ["position", "length"]:
        rows = pd.read_csv(ROOT / folder / f"{task}.csv.gz")
        assert not rows.duplicated(keys+["cid", "sample"]).any()
        assert (rows["middle"] == (rows.valid & (rows.fit > .25) & (rows.fit < .75))).all()
        assert (rows.groupby(keys+["cid"]).size() == 100).all()
        grouped = rows.groupby(keys)
        expected_n = [300 if k[1] == "source" else 100 for k in tab.index]
        np.testing.assert_array_equal(grouped.size().reindex(tab.index), expected_n)
        for outcome in ("valid", "middle"):
            np.testing.assert_allclose(100*grouped[outcome].mean().reindex(tab.index),
                                       tab[f"{outcome}_{task}"])
        # Both halves have an unguided archive. Only the first includes lambda=30.
        for den in ["source", "coord"]:
            name = f"bridge_{task}" + ("_coord" if den == "coord" else "")
            b = pd.read_csv(ROOT / name / "samples.csv.gz")
            offset = 100 if folder == "swaps_check" else 0
            for c in [-1] + ([0, 1, 2] if 30 in weights else []):
                g = b[(b.classifier == c) & b["sample"].between(offset, offset+99)]
                h = rows[(rows.denoiser == den) & (rows.cid == c) &
                         (rows.weight == (0 if c == -1 else 30)) &
                         (rows.classifier == ("none" if c == -1 else "source"))]
                assert len(g) == len(h) == 100
                for key in ["valid", "middle", "fit"]:
                    np.testing.assert_array_equal(g[key], h[key])
    return tab


def report():
    contrasts = []
    for folder, weights in (("swaps", [1, 3, 10, 30]), ("swaps_check", [3])):
        tab = check(folder, weights)
        for w in weights:
            for effect, pairs in [
                ("classifier_on_pilot", [("pilot", "pilot"), ("pilot", "source")]),
                ("classifier_on_source", [("source", "pilot"), ("source", "source")]),
                ("denoiser_with_pilot", [("pilot", "pilot"), ("source", "pilot")]),
                ("denoiser_with_source", [("pilot", "source"), ("source", "source")]),
                ("add_coordinate", [("source", "source"), ("coord", "source")]),
            ]:
                a, b = [tab.loc[d, g, w] for d, g in pairs]
                controls = bool(a.control and b.control)
                delta = b.middle_position - a.middle_position
                contrasts.append(dict(batch=folder, weight=w, change=effect,
                                      before=a.middle_position, after=b.middle_position,
                                      difference_pp=delta, both_controls_pass=controls,
                                      qualified_gain=controls and delta >= 20))
    out = pd.DataFrame(contrasts)
    out.to_csv(ROOT / "swap_effects.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    report()
