"""Run the Deschenaux et al. public code on CPU, keeping the distribution at 64x64.

From the repository root. See SOURCE_AUDIT.md for limitations of this replication.
"""
import ast
import inspect
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch as th
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp/gap"
AUTH = CACHE / "authors"
SOURCE = AUTH / "diff_exp/oai_diffusion"
REV = "823c20d153f0349e22b792e8eff13b3817b23369"
if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=AUTH, text=True).strip() != REV:
    raise RuntimeError("Checkout " + REV)
sys.path[:0] = [str(SOURCE), str(AUTH)]


def read_function(path, name, **namespace):
    """Load just a named function, e.g. to avoid MPI, Lightning or CLI side effects."""
    tree = ast.parse((SOURCE / path).read_text())
    (node,) = [x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == name]
    mod = ast.Module(body=[node], type_ignores=[])
    exec(compile(mod, str(path), "exec"), namespace)
    return namespace[name]


tu = sys.modules["guided_diffusion.train_util"] = types.ModuleType("train_util")
tu.str2dtype = read_function("guided_diffusion/train_util.py", "str2dtype", th=th)
ut = sys.modules["diff_exp.utils"] = types.ModuleType("utils")
for name in ("vassert", "seed_everything"):
    setattr(ut, name, read_function("../utils.py", name))
from diff_exp.data.borders_circles import make_dataset, gen_img_circle  # noqa: E402
from guided_diffusion import unet, script_util as su  # noqa: E402

# Only removes activation recomputation on backward.
unet.checkpoint = lambda fn, inputs, params, flag: fn(*inputs)
ORIG_ATTN = unet.QKVAttentionLegacy.forward


def sdpa(self, qkv):
    b, c, t = qkv.shape
    q, k, v = qkv.reshape(b, self.n_heads, 3, -1, t).transpose(-2, -1).contiguous().unbind(2)
    return F.scaled_dot_product_attention(q, k, v).transpose(-2, -1).reshape(b, c // 3, t)


def verify_sdpa():
    th.manual_seed(17)
    for heads, ch, size in [(4, 24, 256), (4, 32, 64), (2, 64, 64)]:
        x = th.randn(2, 3 * heads * ch, size, requires_grad=True)
        module = unet.QKVAttentionLegacy(heads)
        a, b = (fn(module, x) for fn in (sdpa, ORIG_ATTN))
        w = th.randn_like(a)
        da, db = (th.autograd.grad((y * w).sum(), x)[0] for y in (a, b))
        for v, u in [(a, b), (da, db)]:
            th.testing.assert_close(v, u, rtol=1e-4, atol=1e-5)
        print("max |delta|", heads, ch, size, (a-b).abs().max().item(), (da-db).abs().max().item())


def condition(classifier, weight=30.):
    fun = read_function("scripts/classifier_sample_multi.py", "_cond_fn",
                        th=th, F=F, classifier=classifier)
    return lambda x, t, y=None: fun(x, t, y, th.tensor([[weight, weight]]))


def config(name):
    return yaml.safe_load((SOURCE / "configs" / (name + ".yaml")).read_text())


def dataset():
    d = config("datasets/diff_exp_dataset/black_border_circle_02")["train_dataset"]
    images, labels = make_dataset(d["n_samples"], d["img_size"], d["circle_radius"],
                                  d["seed"], d["epsilon"])
    pixels = th.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 127.5 - 1
    return pixels, th.tensor(labels)


def create(kind, width, depth, sampling=False, fast=True):
    unet.QKVAttentionLegacy.forward = sdpa if fast else ORIG_ATTN
    # Keep the source ratio of groups to base width.
    from guided_diffusion.nn import GroupNorm32
    unet.normalization = lambda c: GroupNorm32(width // (4 if kind == "ddpm" else 2), c)
    cfg = config("scripts/" + ("classifier_sample_multi/border_circles_10_runs_paper"
                              if sampling else "image_train/circles_border_discretized_02"
                              if kind == "ddpm" else "classifier_train/circle_border_smaller"))
    if kind == "ddpm":
        fun = su.create_model_and_diffusion
        cfg.update(dtype="fp32", num_channels=width, num_res_blocks=depth)
    else:
        fun = su.create_classifier_and_diffusion
        cfg.update(classifier_width=width, classifier_depth=depth)
    net, diff = fun(**{k: cfg[k] for k in inspect.signature(fun).parameters})
    return net.to(memory_format=th.channels_last), diff, cfg


def profile():
    import time
    verify_sdpa()
    for kind, w, depth, b in [("ddpm", 32, 1, 8), ("clf", 32, 2, 8), ("ddpm", 16, 1, 8),
                              ("clf", 16, 2, 16), ("ddpm", 32, 2, 4), ("clf", 64, 2, 8)]:
        model, diff, cfg = create(kind, w, depth)
        t = th.arange(b) * 100
        x = th.randn(b, 64, 64, 3).permute(0, 3, 1, 2)
        secs = []
        for _ in range(5):
            start = time.perf_counter()
            model.zero_grad()
            if kind == "ddpm":
                diff.training_losses(model, x, t)["loss"].mean().backward()
            else:
                model(x, t).mean().backward()
            secs.append(time.perf_counter() - start)
        print(kind, w, depth, b, sum(p.numel() for p in model.parameters()),
              round(np.median(secs[1:]), 4), "s/batch (random tensors only)", flush=True)


if __name__ == "__main__":
    profile()
