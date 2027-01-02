"""Draw using the released Gaussian diffusion path. Retain every draw's detector data."""
import argparse
import time

import numpy as np
import pandas as pd
import torch as th

from source import CACHE, ROOT, condition, create, gen_img_circle
from dots import evaluate, summary


def load(group, code, field):
    ckpt = th.load(CACHE / "ck" / group / (code+".pt"), map_location="cpu", weights_only=True)
    d = ckpt["params"]
    net, diff, cfg = create(d["kind"], d["width"], d["depth"], sampling=True)
    net.load_state_dict(ckpt[field])
    assert diff.num_timesteps == 64 and diff.timestep_map[0] == 0 and diff.timestep_map[-1] == 3999
    return net.eval().requires_grad_(False), diff, cfg


@th.no_grad()
def roll_error(model, diff):
    # Leak of absolute position measured on noised circles and standardized by
    # spatial variation. Score error from the epsilon head, not learned variance.
    x = np.stack([np.asarray(gen_img_circle(64, (j, 30), 2)) for j in (7, 20, 32, 57)])
    x = th.tensor(x).float().permute(0, 3, 1, 2)/127.5-1
    rows = []
    for j in (1, 6, 18, 32, 50):
        th.manual_seed(911)
        t = th.full((len(x),), j)
        q = diff.q_sample(x, t)
        tt = th.full((len(x),), diff.timestep_map[j])
        f = model(q, tt)[:, :3]
        a = diff.alphas_cumprod[j]
        d = (q - np.sqrt(1-a)*f)/np.sqrt(a)
        base = (d-d.mean((2, 3), keepdim=True)).square().mean().sqrt().item()
        for shift in (1, 4, 8, 24):
            g = model(q.roll(shift, 3), tt)[:, :3].roll(-shift, 3)
            rms = (g-f).square().mean().sqrt().item() * np.sqrt((1-a)/a)
            rows.append(dict(step=int(tt[0]), sigma=np.sqrt((1-a)/a), shift=shift, abs_rmse=rms,
                             spatial_rms=base, relative=rms/base))
    return pd.DataFrame(rows)


@th.no_grad()
def response(classifier, diff):
    rows = []
    for j in (0, 6, 18, 32, 50):
        th.manual_seed(111)
        for y in (7, 19, 31, 43, 55):
            x = np.stack([np.asarray(gen_img_circle(64, (i, y), 2)) for i in range(2, 62)])
            x = th.tensor(x).float().permute(0, 3, 1, 2)/127.5-1
            t = th.full((60,), j)
            q = x if j == 0 else diff.q_sample(x, t)
            logits = th.cat([classifier(img, th.full((len(img),), diff.timestep_map[j]))
                             for img in q.split(12)])[:, :2]
            for i, p in enumerate(logits.softmax(1)[:, 1].tolist(), start=2):
                rows.append(dict(t=diff.timestep_map[j], x=i, y=y, right=p))
    return pd.DataFrame(rows)


def generate(group, seed, classifier_seed, n, batch, field):
    folder = CACHE / "draws" / group
    dest = ROOT / "gap/results" / (group+"_samples")
    folder.mkdir(exist_ok=True, parents=True)
    dest.mkdir(exist_ok=True, parents=True)
    key = f"ddpm{seed}_{field}_c{classifier_seed}"
    model, diffusion, cfg = load(group, f"ddpm{seed}", field)
    assert list(cfg["class_weights"]) == [30., 30.]
    if classifier_seed >= 0:
        clf, _, _ = load(group, f"clf{classifier_seed}", "raw")
        guide = condition(clf)
        rp = dest / f"response{classifier_seed}.csv"
        if not rp.exists():
            response(clf, diffusion).to_csv(rp, index=False)
    else:
        guide = None
        roll_error(model, diffusion).to_csv(dest / (key+"_shift.csv"), index=False)
    start = time.monotonic()
    frames = []
    assert n % batch == 0
    for i in range(0, n, batch):
        file = folder / f"{key}_b{batch}_{i}.npz"
        if file.exists():
            arr = np.load(file)["img"]
        else:
            # Paired random sequence across the unguided and all guided arms.
            th.manual_seed(i // batch)
            with th.no_grad():
                x = diffusion.p_sample_loop(
                    model, (batch, 3, 64, 64), clip_denoised=cfg["clip_denoised"],
                    cond_fn=guide, model_kwargs={}, device="cpu")
            if not th.isfinite(x).all():
                raise RuntimeError(f"nonfinite {key} {i}")
            arr = ((x+1)*127.5).clamp(0, 255).to(th.uint8).permute(0, 2, 3, 1).contiguous().numpy()
            np.savez_compressed(file, img=arr)
        df = evaluate(arr)
        for threshold in (.25, .75):
            alt = evaluate(arr, threshold)
            df[f"mid{int(100*threshold)}"] = alt.mid
        df["batch_seed"] = i//batch
        df["index"] = np.arange(i, i+batch)
        frames.append(df)
        if i == 0 or (i + batch) % 100 == 0:
            print(key, i+batch, "elapsed", round(time.monotonic()-start, 1), flush=True)
    all_draws = pd.concat(frames, ignore_index=True)
    all_draws.to_csv(dest / (key+".csv.gz"), index=False, compression=dict(method="gzip", mtime=0))
    print(key, summary(all_draws), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="source")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--classifiers", default="-1,0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--field", default="0.9999")
    a = p.parse_args()
    th.set_num_threads(1)
    for cid in map(int, a.classifiers.split(",")):
        generate(a.group, a.seed, cid, a.n, a.batch, a.field)
