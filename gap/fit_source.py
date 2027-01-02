"""Train scaled source DDPM or classifier. Checkpoints can resume after interruption."""
import argparse
import copy
import csv
import json
import random
import time

import numpy as np
import torch as th
import torch.nn.functional as F

from source import CACHE, ROOT, create, dataset, ut
from guided_diffusion.nn import update_ema
from guided_diffusion.resample import UniformSampler


def train(kind, seed, width, depth, batch, group, data_fn=None, factory=create,
          *, flip_dims=(3,), n_classes=2):
    out = ROOT / "gap/results" / group
    folder = CACHE / "ck" / group
    for p in (out, folder):
        p.mkdir(exist_ok=True, parents=True)
    name = f"{kind}{seed}"
    stop = folder / (name + ".pt")
    progress = folder / (name + "_progress.pt")
    if stop.exists():
        print("Already trained", stop)
        return

    if data_fn is None:
        x, y = dataset()
        assert tuple(x.shape) == (1200, 3, 64, 64)
        dot = (x[:, 0] > 0).float()
        assert (dot.sum((1, 2)) == 21).all()
        coords = (dot.sum(1) @ th.arange(64).float()) / 21
        assert th.equal((coords > 31).long(), y)
        assert ((coords <= 11) | (coords >= 52)).all()
    else:
        x, y = data_fn()
    ut.seed_everything(seed)
    model, diffusion, cfg = factory(kind, width, depth)
    ddpm = kind == "ddpm"
    batch = batch or (8 if ddpm else 16)
    params = dict(kind=kind, seed=seed, width=width, depth=depth, batch=batch,
                  npar=sum(p.numel() for p in model.parameters()))
    if ddpm and flip_dims != (3,):
        params["flip_dims"] = list(flip_dims)
    if not ddpm and n_classes != 2:
        params["n_classes"] = n_classes
    print(params, flush=True)
    (out / f"{name}.json").write_text(json.dumps(params, indent=2) + "\n")
    opt = th.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    stop_at = cfg["max_n_steps" if ddpm else "iterations"]
    sched = UniformSampler(diffusion)
    ema = {str(r): copy.deepcopy(model).requires_grad_(False)
           for r in (float(cfg["ema_rate"]), .999)} if ddpm else {}
    start = 0
    perm = None
    log = []
    if progress.exists():
        # Only the checkpoint written by this function under the ignored local cache.
        state = th.load(progress, map_location="cpu", weights_only=False)
        assert params == state["params"]
        model.load_state_dict(state["raw"])
        for k, v in ema.items():
            v.load_state_dict(state[k])
        opt.load_state_dict(state["opt"])
        th.set_rng_state(state["torch"])
        np.random.set_state(state["numpy"])
        random.setstate(state["python"])
        perm, start, log = state["perm"], state["step"], state["log"]
        print("Resuming", start)
        del state

    clock = time.monotonic()
    accum = []
    epoch = len(x) // batch
    for step in range(start, stop_at):
        j = step % epoch
        if j == 0:
            perm = th.randperm(len(x))
        i = perm[j * batch:(j+1) * batch]
        img = x[i]
        if ddpm:
            flip = th.rand(batch) < .5
            img[flip] = img[flip].flip(flip_dims)
        img = img.contiguous(memory_format=th.channels_last)
        t, w = sched.sample(batch, "cpu")
        opt.zero_grad(set_to_none=True)
        if ddpm:
            parts = diffusion.training_losses(model, img, t)
            loss = (parts["loss"] * w).mean()
            aux = parts["mse"].detach().mean().item()
        else:
            logits = model(diffusion.q_sample(img, t), timesteps=t)
            loss = F.cross_entropy(logits, y[i])
            aux = (logits[:, :n_classes].argmax(1) == y[i]).float().mean().item()
        if not th.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss at {step}")
        loss.backward()
        opt.step()
        for r, v in ema.items():
            update_ema(v.parameters(), model.parameters(), rate=float(r))
        accum.append((loss.item(), aux))
        n = step + 1
        if n % 100 == 0:
            row = [n] + np.mean(accum, axis=0).tolist()
            log.append(row)
            with (out / f"{name}.csv").open("w") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["step", "loss", "mse" if ddpm else f"acc{n_classes}"])
                writer.writerows(log)
            accum = []
        if n == start+10 or n % 100 == 0:
            print(n, round(time.monotonic()-clock, 2), (log[-1] if log else accum[-1]), flush=True)
        if n % 1000 == 0 or n == stop_at:
            state = dict(params=params, raw=model.state_dict(), step=n,
                         **{k: v.state_dict() for k, v in ema.items()})
            dest = stop if n == stop_at else progress
            if n < stop_at:
                state.update(opt=opt.state_dict(), perm=perm, torch=th.get_rng_state(),
                             numpy=np.random.get_state(), python=random.getstate(), log=log)
            th.save(state, dest.with_suffix(".writing"))
            dest.with_suffix(".writing").replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["ddpm", "clf"])
    p.add_argument("seeds")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--depth", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--group", default="source")
    a = p.parse_args()
    th.set_num_threads(1)
    for seed in map(int, a.seeds.split(",")):
        train(a.kind, seed, a.width, a.depth or (1 if a.kind == "ddpm" else 2),
              a.batch, a.group)
