"""Forward-only tests of the rewards in the submitted probe3.py, plus controls."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from halfway import learn
from halfway.controls import csv
from halfway.protocol import CK, base, classifiers, data, draws, net

LEVELS = (.1, .5, 1., 2.)


def cases(task, seed):
    """Match the original ordered RNG calls on the first three tasks."""
    tasks = ("position", "orientation", "length", "intensity", "radius", "separation")
    rng = np.random.default_rng(3+1000*seed)
    if task in tasks:
        rng.random(3*3*96*tasks.index(task))

    def render(lo, hi):
        return np.array([data.render(task, z, rng.random(), rng.random())
                         for z in rng.uniform(lo, hi, 96)], dtype="f4")

    center = render(.42, .58)
    a, b = render(0, .15), render(.85, 1)
    return {"real": center, "ends": np.concatenate([a, b]), "blank": -np.ones_like(a),
            "maximum": np.maximum(a, b), "blend": (a+b)*.5}


def diagnostics(logits):
    logp = F.log_softmax(logits, 1)
    raw = logp[:, :2].sum(1)
    core = F.log_softmax(logits[:, :2], 1)
    q = core[:, 0].exp()
    accept = torch.logsumexp(logp[:, :2], 1)
    torch.testing.assert_close(raw, core.sum(1)+2*accept, rtol=1e-5, atol=5e-6)
    return torch.stack([raw, (q-.5).abs(), 1-accept.exp(), core.sum(1)], 1)


@torch.no_grad()
def measure(x, cl, sigma, diff):
    ref = torch.tensor(x, dtype=torch.float32)[:, None].repeat(6, 1, 1, 1)
    if diff is None:
        y = (ref+sigma*torch.randn_like(ref))/(sigma*sigma+net.SD**2)**.5
        t = torch.full((len(y),), float(np.log(sigma)))/4
        values = sum(diagnostics(m(y, t)) for m in cl)/len(cl)
        actual = sigma
    else:
        levels = np.sqrt((1/diff.alphas_cumprod-1)/3)
        j = int(abs(levels-sigma).argmin())
        actual = levels[j]
        noisy = diff.q_sample(ref.repeat(1, 3, 1, 1), torch.full((len(ref),), j))
        values = []
        for y in noisy.split(40):
            t = torch.full((len(y),), diff.timestep_map[j])
            values.append(diagnostics(cl[0](y, t)[:, :3]))
        values = torch.cat(values)
    assert torch.isfinite(values).all()
    names = ("reward", "imbalance", "p_reject", "balance_reward")
    return dict(zip(names, values.median(dim=0).values.tolist(), strict=True),
                effective_sigma=actual, inputs=len(x), repeats=6)


def probe(method, task, seed):
    """Full three-class judge. Matched original reward calls precede extras."""
    dest = base(method, task, seed)/"probe.csv"
    if dest.exists():
        return
    _, nets, diff = learn.models(method, task, seed)
    tests = cases(task, seed)
    rows = []
    for cid in [-1] if method == "pilot" else classifiers(seed):
        if method == "pilot":
            cl = nets["reject"]
            state = torch.load(CK/f"{task}_{seed}_probe_rng.pt", weights_only=True)
            torch.set_rng_state(state)
        else:
            cl = [nets["reject"][classifiers(seed).index(cid)]]
            torch.manual_seed(917+cid)
        tests["drawn_reject"] = draws(method, task, seed, "reject", cid)
        tests["drawn_binary"] = draws(method, task, seed, "binary", cid)
        tests["drawn_renorm"] = draws(method, task, seed, "renorm", cid)
        for batch in [("real", "ends", "blank", "drawn_reject"),
                      ("maximum", "blend", "drawn_binary", "drawn_renorm")]:
            for sigma in LEVELS:
                for case in batch:
                    m = measure(tests[case], cl, sigma, diff)
                    rows.append(dict(method=method, task=task, seed=seed, cid=cid,
                                     case=case, sigma=sigma, **m))
    csv(pd.DataFrame(rows), dest)
    print("Reward probe", method, task, seed, "complete", flush=True)
