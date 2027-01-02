"""Run authors' procedure with the actual 16x16 pilot input distribution."""
import argparse
import copy
import time
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch import nn

from conflict import score
from fit_source import train
from pilot import CACHE, RESULTS, data
from source import condition, create, su


def inputs(task):
    x, y, z = data.dataset(task, 6000, 0)
    assert ((z <= .2) | (z >= .8)).all()
    return torch.tensor(x)[:, None].repeat(1, 3, 1, 1), torch.tensor(y)


def ramp(module, args, out):
    return out + module.coeff * module.axis


def create16(kind, width, depth, sampling=False, coord=False):
    # The source factory accepts 64 as its minimum nominal size. Keep its
    # channel multipliers and attention stages. Set actual spatial size inside
    # the constructors so the encoder initializes its 2x2 positional embedding.
    key = "UNetModel" if kind == "ddpm" else "EncoderUNetModel"
    constructor = getattr(su, key)

    def resized(**kwargs):
        return constructor(**dict(kwargs, image_size=16))

    setattr(su, key, resized)
    try:
        m, d, cfg = create(kind, width, depth, sampling)
    finally:
        setattr(su, key, constructor)
    if coord:
        assert kind == "ddpm"
        first = m.input_blocks[0][0]
        first.register_buffer("axis", torch.linspace(-1., 1., 16).view(1, 1, 1, 16))
        first.coeff = nn.Parameter(torch.zeros(1, width, 1, 1))
        first.register_forward_hook(ramp)
    return m, d, cfg


def group(task, coord):
    return "bridge_" + task + ("_coord" if coord else "")


def load(task, coord, kind, seed):
    root = CACHE / "ck" / group(task, coord)
    ckpt = torch.load(root / f"{kind}{seed}.pt", weights_only=True)
    p = ckpt["params"]
    m, diff, cfg = create16(kind, p["width"], p["depth"], sampling=True, coord=coord)
    m.load_state_dict(ckpt["raw" if kind == "clf" else "0.9999"])
    return m.eval().requires_grad_(False), diff


@torch.no_grad()
def shifts(m, task, d, coord):
    x = inputs(task)[0][:64]
    torch.manual_seed(211)
    noise = torch.randn_like(x)
    rows = []
    for j in (1, 6, 18, 32, 50):
        q = d.q_sample(x, torch.full((len(x),), j), noise=noise)
        t = torch.full((len(x),), d.timestep_map[j])
        y = m(q, t)[:, :3]
        sigma = np.sqrt(1/d.alphas_cumprod[j]-1.)
        f = q/np.sqrt(d.alphas_cumprod[j]) - sigma*y
        rms = (f - f.mean((2, 3), keepdim=True)).square().mean().sqrt().item()
        for shift in (1, 4, 6):
            g = m(q.roll(shift, 3), t)[:, :3].roll(-shift, 3)
            delta = (g-y).square().mean().sqrt().item()*sigma
            rows.append(dict(step=int(t[0]), sigma=sigma, shift=shift, abs_rmse=delta,
                             spatial_rms=rms, relative=delta/rms,
                             gain=m.input_blocks[0][0].coeff.norm().item() if coord else 0.))
    return pd.DataFrame(rows)


def generate(task, coord):
    key = group(task, coord)
    root = RESULTS / key
    save = CACHE / "draws" / key
    save.mkdir(exist_ok=True, parents=True)
    model, d = load(task, coord, "ddpm", 0)
    shifts(model, task, d, coord).to_csv(root / "shifts.csv", index=False)
    frames = []
    for cid in (-1, 0, 1, 2):
        guide = None if cid < 0 else condition(load(task, False, "clf", cid)[0])
        imgs = []
        for batch in range(10):
            file = save / f"c{cid}_{batch}.npz"
            if not file.exists():
                torch.manual_seed(batch)
                with torch.no_grad():
                    x = d.p_sample_loop(model, (20, 3, 16, 16), clip_denoised=True, cond_fn=guide,
                                        model_kwargs={}, device="cpu")
                assert torch.isfinite(x).all()
                arr = ((x+1)*127.5).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
                np.savez_compressed(file, img=arr)
            imgs.append(np.load(file)["img"])
        rgb = np.concatenate(imgs).astype("f4")/127.5-1
        gray = rgb.mean(3)
        df = score(gray, task, f"classifier{cid}")
        df["channel_var"] = rgb.var(3).mean((1, 2))
        df["classifier"] = cid
        frames.append(df)
        print(key, cid, len(df), df.valid.sum(), df.middle.sum(), flush=True)
    pd.concat(frames).to_csv(root / "samples.csv.gz", index=False,
                             compression=dict(method="gzip", mtime=0))


def check():
    x = torch.randn(8, 3, 16, 16)
    t = torch.arange(8)
    torch.manual_seed(0)
    base, _, _ = create16("ddpm", 16, 1)
    torch.manual_seed(0)
    alt, diff, _ = create16("ddpm", 16, 1, coord=True)
    layer = alt.input_blocks[0][0]
    test = copy.deepcopy(alt).input_blocks[0][0]
    assert (base.input_blocks[0][0](x) == layer(x)).all()
    with torch.no_grad():
        test.coeff.fill_(1.)
        torch.testing.assert_close(test(x) - layer(x), test.axis.expand_as(test(x)))
    clf, _, _ = create16("clf", 16, 2)
    assert clf(x, t).shape == (8, 1000)
    assert alt(x, t).shape == (8, 6, 16, 16)
    print("bridge classifier and ramp hooks OK")
    t0 = time.monotonic()
    for _ in range(10):
        alt.zero_grad()
        diff.training_losses(alt, x, t)["loss"].mean().backward()
    print("random benchmark", (time.monotonic()-t0)/10)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["length", "position", "check"])
    p.add_argument("--stages", default="base,clf,coord,sample")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.task == "check":
        check()
    else:
        for stage in a.stages.split(","):
            if stage in ("base", "coord"):
                coord = stage == "coord"
                train("ddpm", 0, 16, 1, 8, group(a.task, coord), partial(inputs, a.task),
                      partial(create16, coord=coord))
            elif stage == "clf":
                for seed in range(3):
                    train("clf", seed, 16, 2, 16, group(a.task, False), partial(inputs, a.task),
                          create16)
            elif stage == "sample":
                for coord in (False, True):
                    generate(a.task, coord)
            else:
                raise ValueError(stage)
