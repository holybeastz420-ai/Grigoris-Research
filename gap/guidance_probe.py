"""Does the target of two-class guidance distinguish a valid middle from a blank?"""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from conflict import classifiers
from pilot import RESULTS, data, net


def cases(name, n=256):
    rng = np.random.default_rng(523)
    a, b = rng.random((2, n))
    x = {}
    for group, z in (("left", .1), ("middle", .5), ("right", .9)):
        x[group] = torch.from_numpy(np.stack(
            [data.render(name, z, i, j) for i, j in zip(a, b)]).astype("f4"))[:, None]
    x["blank"] = torch.full_like(x["left"], -1.)
    x["union"] = torch.maximum(x["left"], x["right"])
    x["blend"] = (x["left"] + x["right"])/2.
    return x


def evaluate(name):
    cls = classifiers(name)
    task = cases(name)
    torch.manual_seed(291)
    noise = torch.randn_like(task["blank"])
    rows = []
    for sigma in (.02, .1, .6, 1., 2., 4., 12.):
        for group, im in task.items():
            y = (im + sigma*noise).requires_grad_()
            s = torch.full((len(y),), sigma)
            logits = torch.stack([m(y/(sigma**2+net.SD**2)**.5, s.log()/4) for m in cls])
            # Same ensemble log objective as in the supplied sample_cg.
            obj = F.log_softmax(logits, 2).sum(2).mean(0)
            grad = torch.autograd.grad(obj.sum(), y)[0]
            penalty = -np.log(4) - obj.detach()
            change = (sigma**2*grad).flatten(1).norm(dim=1)
            p = logits.detach().softmax(2)[:, :, 1].mean(0)
            rows.append(dict(task=name, sigma=sigma, case=group, n=len(im), right=p.mean().item(),
                             median_penalty=penalty.median().item(), mean_penalty=penalty.mean().item(),
                             step_norm=change.mean().item()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.concat([evaluate(task) for task in ("position", "length")])
    df.to_csv(RESULTS / "classifier_objective.csv", index=False)
    print(df[df.sigma.isin([.1, 1.])].pivot_table(index=["task", "sigma"], columns="case",
                                                 values="median_penalty").round(3))
