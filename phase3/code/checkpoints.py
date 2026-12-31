"""Weight-only SwiGLU analysis. Run from the repo with one BLAS thread."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

from common import RESULTS, csv_output, write_table
from fetch import MODELS, directory, verified

N_SHUFFLES = 199
N_STRATA = 16


class Checkpoint:
    """Read only expected BF16 tensors from a pinned, hash-verified checkpoint."""

    def __init__(self, record):
        self.path = directory(record) / "model.safetensors"
        cfg = directory(record) / "config.json"
        if (not verified(self.path, record["weights_sha256"])
                or not verified(cfg, record["config_sha256"])):
            raise IOError(f"Run fetch.py to obtain verified files for {record['id']}")
        config = json.loads(cfg.read_text())
        assert config["hidden_act"] == "silu" and not config.get("mlp_bias", False)
        assert config["model_type"] in ("llama", "qwen2")
        assert (config["num_hidden_layers"], config["hidden_size"],
                config["intermediate_size"]) == (record["layers"], record["d"], record["m"])
        with open(self.path, "rb") as file:
            size = int.from_bytes(file.read(8), "little")
            assert 0 < size < 10**7
            self.header = json.loads(file.read(size))
            self.start = 8 + size
        assert not any(".mlp." in k and k.endswith(".bias") for k in self.header)
        self.m, self.d = record["m"], record["d"]

    def tensor(self, name, shape):
        entry = self.header[name]
        assert entry["dtype"] == "BF16"
        assert tuple(entry["shape"]) == shape
        lo, hi = entry["data_offsets"]
        assert hi - lo == math.prod(shape) * 2 and lo >= 0
        data = np.memmap(self.path, dtype="<u2", mode="r", shape=shape, offset=self.start + lo)
        # BF16 contains the high 16 bits of a binary32 word.
        a = (data.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite weight in {name}")
        return a

    def layer(self, idx):
        key = f"model.layers.{idx}."
        g = self.tensor(key + "mlp.gate_proj.weight", (self.m, self.d))
        v = self.tensor(key + "mlp.up_proj.weight", (self.m, self.d))
        a = self.tensor(key + "mlp.down_proj.weight", (self.d, self.m)).T.copy()
        gain = self.tensor(key + "post_attention_layernorm.weight", (self.d,))
        return g, v, a, gain


def lengths(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def unit(x):
    return x / lengths(x)[:, None]


def iso(d):
    return math.exp(math.lgamma(d / 2) - math.lgamma((d + 1) / 2)) / math.sqrt(math.pi)


def derangement(rng, n):
    ids = np.arange(n)
    while True:
        perm = rng.permutation(n)
        if (ids != perm).all():
            return perm


def describe(c):
    z = np.abs(c)
    return dict(mean=z.mean(), median=np.median(z), q90=np.quantile(z, .90),
                q99=np.quantile(z, .99), gt50=(z > .5).mean(), gt90=(z > .9).mean(),
                signed=c.mean(), negative=(c < 0).mean())


def analyze(g, v, a, seed):
    n, d = g.shape
    rng = np.random.default_rng(seed)
    valid = (lengths(g) > 0) & (lengths(v) > 0)
    g, v, a = g[valid], v[valid], a[valid]
    k = len(g)
    if k < 2 * N_STRATA:
        raise ValueError("Too few nonzero pairs to stratify")
    indices = np.arange(k)
    # One matrix gives all off-diagonals and exact random-pair expectations.
    pair = unit(g) @ unit(v).T
    c = np.diag(pair).copy()
    np.abs(pair, out=pair)
    off = (pair.sum() - np.abs(c).sum()) / (k * (k - 1))
    strength = lengths(v) * lengths(a)
    order = np.argsort(strength, kind="stable")
    strata = np.array_split(order, N_STRATA)
    within = sum((pair[np.ix_(ix, ix)].sum() - np.abs(c[ix]).sum()) / (len(ix) - 1)
                 for ix in strata) / k
    null = np.array([pair[indices, derangement(rng, k)].mean() for _ in range(N_SHUFFLES)])
    del pair
    scale = np.geomspace(.25, 4., k)
    scale[::2] *= -1
    vt = v * scale[:, None]
    at = a / scale[:, None]
    c2 = np.einsum("ij,ij->i", unit(g), unit(vt))
    c_err = np.max(np.abs(np.abs(c2) - np.abs(c)))
    x = rng.standard_normal((3, d))
    s = x @ g.T
    gate = s * expit(s)
    y = (gate * (x @ v.T)) @ a
    y2 = (gate * (x @ vt.T)) @ at
    out_err = np.linalg.norm(y2 - y) / max(np.linalg.norm(y), 1e-30)
    if c_err >= 1e-10 or out_err >= 1e-10:
        raise ArithmeticError("Sign/scale invariance failed")
    stats = dict(valid=k, skipped=n-k, **describe(c), isotropic=iso(d), mismatch=off,
                 matched_strength=within, excess=np.abs(c).mean()-off,
                 reparam_signed=c2.mean(), max_cos_error=c_err, output_error=out_err)
    all_c = np.full(n, np.nan)
    all_c[valid] = c
    return stats, all_c, null


def study(out):
    layer_rows, shuffles, summary, histogram = [], [], [], []
    bins = np.linspace(0., 1., 51)
    with csv_output(out / "checkpoint_rows.csv.gz") as file:
        rows = csv.writer(file, lineterminator="\n")
        rows.writerow(["model", "layer", "neuron", "cos_raw", "cos_folded"])
        for model_id, rec in enumerate(MODELS):
            print("Checking", rec["id"], flush=True)
            model = rec["id"].split("/")[-1]
            data = Checkpoint(rec)
            cosines = {"raw": [], "folded": []}
            shuff = {"raw": [], "folded": []}
            for layer in range(rec["layers"]):
                g, v, a, gain = data.layer(layer)
                for basis, factor in (("raw", 1.), ("folded", gain)):
                    stats, c, null = analyze(g * factor, v * factor, a,
                                             [9031, model_id, layer])
                    cosines[basis].append(c)
                    shuff[basis].append(null)
                    layer_rows.append(dict(model=model, basis=basis, layer=layer, **stats))
                for i, (cr, cf) in enumerate(zip(cosines["raw"][-1], cosines["folded"][-1])):
                    rows.writerow([model, layer, i, f"{cr:.10g}", f"{cf:.10g}"])
            for basis, all_c in cosines.items():
                c = np.concatenate(all_c)
                c = c[np.isfinite(c)]
                vals = [r for r in layer_rows if r["model"] == model and r["basis"] == basis]
                means = {k: np.mean([r[k] for r in vals]) for k in
                         ["mean", "isotropic", "mismatch", "matched_strength", "excess",
                          "signed", "reparam_signed"]}
                null = np.mean(shuff[basis], axis=0)
                pos = np.mean([r["excess"] > 0 for r in vals])
                stats = {**describe(c), **means}
                summary.append(dict(model=model, basis=basis, layers=rec["layers"], d=rec["d"],
                                    pairs=len(c), skipped=rec["layers"] * rec["m"] - len(c),
                                    **stats, null025=np.quantile(null, .025),
                                    null975=np.quantile(null, .975), positive_layers=pos,
                                    passes=int(means["excess"] >= .02 and pos >= .75),
                                    max_cos_error=max(r["max_cos_error"] for r in vals),
                                    max_output_error=max(r["output_error"] for r in vals)))
                for i, z in enumerate(null):
                    shuffles.append(dict(model=model, basis=basis, draw=i, mean=z))
                hist = np.histogram(np.abs(c).clip(0, 1), bins=bins)[0]
                for start, stop, count in zip(bins[:-1], bins[1:], hist):
                    histogram.append(dict(model=model, basis=basis, lo=start, hi=stop, count=count))
                print(model, basis, "mean/mismatch", round(means["mean"], 5),
                      round(means["mismatch"], 5), flush=True)
    for key, records in (("models", summary), ("layers", layer_rows),
                         ("null", shuffles), ("histogram", histogram)):
        write_table(out / f"checkpoint_{key}.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=RESULTS)
    study(parser.parse_args().out)
