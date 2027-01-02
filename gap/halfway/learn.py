"""Train or load a single preassigned model block without reverse sampling."""
import hashlib
import json
import time
from functools import partial

import torch

import pilot
from halfway.protocol import CK, CACHE, ROOT, base, classifiers, data, broken


def source_group(task, seed, reject=False):
    if not reject and seed == 0 and task in ("position", "length"):
        return f"bridge_{task}"
    return "halfway_source/"+task+f"_{seed}"+("_damage" if reject else "")


def source_path(task, seed, cid=None, reject=False):
    name = f"ddpm{seed}" if cid is None else f"clf{cid}"
    return CACHE/"ck"/source_group(task, seed, reject)/(name+".pt")


def pilot_path(task, cid, reject):
    return CK/f"{task}_{cid}_{'damage' if reject else 'binary'}.pt"


def data_for_guide(method, task, seed, cid):
    """Same source images, damaged images and type codes as training."""
    n, ds = (5000, cid+7) if method == "pilot" else (6000, seed)
    x, y, z = data.dataset(task, n, ds)
    assert ((z <= .2) | (z >= .8)).all()
    g = torch.Generator().manual_seed(900+cid)
    kinds = torch.randint(0, 4, (n,), generator=g)
    g.manual_seed(900+cid)
    img = torch.from_numpy(x)[:, None]
    bad = broken.damage(img, g)
    return img, torch.from_numpy(y), z, bad, kinds


def rgb(task, seed, damage_cid=None):
    if damage_cid is None:
        x, y, z = data.dataset(task, 6000, seed)
        assert ((z <= .2) | (z >= .8)).all()
        x, y = torch.from_numpy(x)[:, None], torch.from_numpy(y)
    else:
        x, y, _, bad, _ = data_for_guide("source", task, seed, damage_cid)
        x = torch.cat([x, bad])
        y = torch.cat([y, torch.full_like(y, 2)])
    return x.repeat(1, 3, 1, 1), y


def fit_source(task, seed):
    from fit_source import train
    from bridge import create16
    files = []
    group = source_group(task, seed)
    den = source_path(task, seed)
    train("ddpm", seed, 16, 1, 8, group, partial(rgb, task, seed), create16,
          flip_dims=(2, 3) if task == "orientation" else (3,))
    files.append(den)
    for cid in classifiers(seed):
        for reject in (False, True):
            train("clf", cid, 16, 2, 16, source_group(task, seed, reject),
                  partial(rgb, task, seed, cid if reject else None),
                  create16, n_classes=3 if reject else 2)
            files.append(source_path(task, seed, cid, reject))
    return files


def fit_pilot(task, seed):
    CK.mkdir(exist_ok=True, parents=True)
    path = pilot.path("pilot", task, seed)
    if not path.exists():
        pilot.train("pilot", task, seed)
    files = [path]
    for reject in (False, True):
        for cid in classifiers(seed):
            out = pilot_path(task, cid, reject)
            if not out.exists():
                print("guide", task, cid, "reject", reject, flush=True)
                model = broken.train3(task, cid, broken=reject)
                if reject and cid == classifiers(seed)[-1]:
                    # The next noise in probe3.py comes directly after this fit.
                    state = CK/f"{task}_{seed}_probe_rng.pt"
                    torch.save(torch.get_rng_state(), state)
                assert all(torch.isfinite(v).all() for v in model.parameters())
                temp = out.with_suffix(".writing")
                torch.save(model.state_dict(), temp)
                temp.replace(out)
            files.append(out)
    return files


def manifest(method, task, seed):
    folder = base(method, task, seed)
    folder.mkdir(exist_ok=True, parents=True)
    meta = folder/"fits.json"
    if not meta.exists():
        start = time.monotonic()
        files = (fit_pilot if method == "pilot" else fit_source)(task, seed)
        row = dict(method=method, task=task, seed=seed, classifier_ids=classifiers(seed),
                   denoiser_steps=2000 if method == "pilot" else 30000,
                   classifier_steps=1500 if method == "pilot" else 3000,
                   denoiser_data_seed=seed,
                   clean_per_classifier=5000 if method == "pilot" else 6000,
                   corruption_seeds=[900+c for c in classifiers(seed)],
                   guide_data_seeds=[c+7 if method == "pilot" else seed for c in classifiers(seed)],
                   sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in files})
        assert len(row["sha256"]) == 7
        temp = meta.with_suffix(".pending")
        temp.write_text(json.dumps(row, indent=2)+"\n")
        temp.replace(meta)
        print("Fitted", method, task, seed, round(time.monotonic()-start, 1), flush=True)
    verify(method, task, seed)


def verify(method, task, seed):
    h = json.loads((base(method, task, seed)/"fits.json").read_text())
    assert [h["method"], h["task"], h["seed"]] == [method, task, seed]
    assert len(h["sha256"]) == 7
    for path, digest in h["sha256"].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checkpoint changed: {path}")


def load_source(task, seed, cid=None, reject=False):
    from bridge import create16
    saved = torch.load(source_path(task, seed, cid, reject), weights_only=True)
    cfg = saved["params"]
    assert cfg["seed"] == (seed if cid is None else cid)
    m, d, _ = create16(cfg["kind"], cfg["width"], cfg["depth"], sampling=True)
    m.load_state_dict(saved["0.9999" if cid is None else "raw"])
    return m.eval().requires_grad_(False), d


def models(method, task, seed):
    verify(method, task, seed)
    nets = {"binary": [], "reject": []}
    for arm in nets:
        reject = arm == "reject"
        for cid in classifiers(seed):
            if method == "pilot":
                m = broken.Clf3(3 if reject else 2)
                m.load_state_dict(torch.load(pilot_path(task, cid, reject), weights_only=True))
                m.eval().requires_grad_(False)
            else:
                m, _ = load_source(task, seed, cid, reject)
            nets[arm].append(m)
    if method == "pilot":
        return pilot.model("pilot", task, seed), nets, None
    den, diffusion = load_source(task, seed)
    return den, nets, diffusion
