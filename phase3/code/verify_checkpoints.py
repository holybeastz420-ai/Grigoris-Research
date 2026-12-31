"""Cross-check decoded rows, reductions and random controls independently."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine

from common import RESULTS
from fetch import MODELS, directory
from checkpoints import derangement, analyze


def check_null():
    rng = np.random.default_rng(18)
    g, v, a = rng.normal(size=(3, 96, 10))
    g[2] = 0
    result, c, _ = analyze(g, v, a, 531)
    assert np.isnan(c[2]) and result["skipped"] == 1
    g, v, a = (np.delete(x, 2, axis=0) for x in (g, v, a))
    ids = np.arange(len(g))
    for _ in range(100):
        perm = derangement(rng, len(g))
        assert np.array_equal(np.sort(perm), ids) and np.all(ids != perm)
    dots = np.array([[abs(1 - cosine(x, y)) for y in v] for x in g])
    np.testing.assert_allclose(np.diag(dots), abs(np.delete(c, 2)))
    np.testing.assert_allclose(result["mismatch"], dots[~np.eye(len(dots), dtype=bool)].mean())
    bins = np.array_split(np.argsort(np.linalg.norm(v, axis=1) * np.linalg.norm(a, axis=1)), 16)
    ref = [np.mean([dots[i, j] for j in group if i != j]) for group in bins for i in group]
    np.testing.assert_allclose(np.mean(ref), result["matched_strength"])


def read_vector(stream, header, base, name, row, d):
    # Read the BF16 bytes directly, reconstruct each number with Python's struct.
    stream.seek(base + header[name]["data_offsets"][0] + row * d * 2)
    return np.array([struct.unpack("<f", b"\x00\x00" + stream.read(2))[0] for _ in range(d)])


def verify(out):
    check_null()
    rows = pd.read_csv(out / "checkpoint_rows.csv.gz")
    assert not rows.duplicated(["model", "layer", "neuron"]).any()
    totals = pd.read_csv(out / "checkpoint_models.csv").set_index(["model", "basis"])
    layers = pd.read_csv(out / "checkpoint_layers.csv").set_index(["model", "basis", "layer"])
    null = pd.read_csv(out / "checkpoint_null.csv")
    hist = pd.read_csv(out / "checkpoint_histogram.csv")
    assert len(rows) == sum(m["layers"] * m["m"] for m in MODELS)
    for rec in MODELS:
        model = rec["id"].split("/")[-1]
        table = rows[rows.model == model]
        assert len(table) == rec["layers"] * rec["m"]
        with open(directory(rec) / "model.safetensors", "rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(size))
            for layer, block in table.groupby("layer"):
                prefix = f"model.layers.{layer}."
                assert np.array_equal(block.neuron.to_numpy(), np.arange(rec["m"]))

                def read(key, idx):
                    return read_vector(f, header, size + 8, prefix + key + ".weight", idx, rec["d"])

                gain = read("post_attention_layernorm", 0)
                for idx in [0, rec["m"] // 2, rec["m"] - 1]:
                    g = read("mlp.gate_proj", idx)
                    v = read("mlp.up_proj", idx)
                    for basis, mult in (("raw", 1.), ("folded", gain)):
                        expected = 1 - cosine(g * mult, v * mult)
                        got = block.iloc[idx]["cos_" + basis]
                        np.testing.assert_allclose(expected, got, atol=6e-11, rtol=0.)
                for basis in ("raw", "folded"):
                    z = block["cos_" + basis].abs()
                    l = layers.loc[(model, basis, layer)]
                    assert z.count() == l.valid
                    np.testing.assert_allclose(z.mean(), l["mean"], atol=6e-11, rtol=0.)
        for basis in ("raw", "folded"):
            t = totals.loc[(model, basis)]
            ref = null[(null.model == model) & (null.basis == basis)]["mean"]
            z = table["cos_" + basis].abs().dropna()
            assert len(ref) == 199 and len(z) == t.pairs
            assert hist[(hist.model == model) & (hist.basis == basis)]["count"].sum() == len(z)
            np.testing.assert_allclose(z.median(), t["median"], atol=6e-11, rtol=0.)
            np.testing.assert_allclose(ref.quantile([.025, .975]), [t.null025, t.null975])
            np.testing.assert_allclose(t["mean"] - t.mismatch, t.excess)
            # For these actual checkpoints, all rows were retained.
            if not t.skipped:
                np.testing.assert_allclose(z.mean(), t["mean"], atol=6e-11, rtol=0.)
            print(model, basis, "verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RESULTS)
    verify(ap.parse_args().out)
