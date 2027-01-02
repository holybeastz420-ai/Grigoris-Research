"""Reproduce the uploaded sampler and apply the same objective switch in the DDPM."""
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from halfway import learn
from halfway.protocol import ARMS, LAM, N, base, broken, classifiers, draw_groups, pack, stage


class FirstTwo(nn.Module):
    def __init__(self, clf):
        super().__init__()
        self.model = clf

    def forward(self, x, time):
        return self.model(x, time)[:, :2]


def objective(nets, arm):
    if arm in ("binary", "unguided"):
        return nets["binary"]
    if arm == "renorm":
        return [FirstTwo(cl) for cl in nets["reject"]]
    if arm != "reject":
        raise ValueError(arm)
    return nets["reject"]


def source_condition(clf, arm):
    from source import condition, read_function
    w = float(LAM["source"])
    if arm == "unguided":
        return None
    if arm != "reject":
        return condition(clf, w)
    # The source routine truncates *before* softmax to the number of weights.
    # Include the third logit in the normalizer, but attach zero target weight.
    guide = read_function("scripts/classifier_sample_multi.py", "_cond_fn",
                          th=torch, F=F, classifier=clf)
    return lambda x, t, y=None: guide(x, t, y, torch.tensor([[w, w, 0.]]))


@torch.no_grad()
def source_draw(den, classifier, diffusion, arm, seed):
    out = []
    guide = source_condition(classifier, arm)
    for batch in range(N//20):
        torch.manual_seed(12000+100*seed+batch)
        x = diffusion.p_sample_loop(den, (20, 3, 16, 16), clip_denoised=True,
                                    model_kwargs={}, device="cpu", cond_fn=guide)
        assert torch.isfinite(x).all()
        out.append(((x+1)*127.5).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy())
    return np.concatenate(out)


def run(method, task, seed):
    folder = base(method, task, seed)
    if stage(task) == "holdout":
        from halfway.freeze import verify_before_draw
        verify_before_draw(task, seed)
    den, nets, diffusion = learn.models(method, task, seed)
    for arm in ARMS:
        chosen = objective(nets, arm)
        for cid in draw_groups(method, seed, arm):
            name = f"{arm}_{cid}"
            if (folder/f"{name}.npz").exists():
                continue
            start = time.monotonic()
            if method == "pilot":
                w = 0 if arm == "unguided" else LAM["pilot"]
                x = broken.sample_cg(den, chosen, N, w, seed=3+1000*seed)
            else:
                m = None if cid < 0 else chosen[classifiers(seed).index(cid)]
                x = source_draw(den, m, diffusion, arm, seed)
            assert len(x) == N and np.isfinite(x).all()
            pack(folder, name, x)
            print("Drew", method, task, seed, name, round(time.monotonic()-start, 1), flush=True)
