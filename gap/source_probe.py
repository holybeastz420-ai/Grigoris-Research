"""Compare endpoint, blank, two-dot and middle penalties under the fitted source classifiers."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from source import ROOT, gen_img_circle
from sample_source import load


@torch.no_grad()
def evaluate(cid):
    clf, d, _ = load("source", "clf"+str(cid), "raw")
    imgs = {}
    for label, x in (("left", 7), ("middle", 31), ("right", 56)):
        raw = np.stack([np.asarray(gen_img_circle(64, (x, y), 2)) for y in range(2, 62)])
        imgs[label] = torch.tensor(raw).float().permute(0, 3, 1, 2)/127.5-1
    imgs["blank"] = torch.full_like(imgs["left"], -1.)
    imgs["union"] = torch.maximum(imgs["left"], imgs["right"])
    imgs["blend"] = .5*(imgs["left"] + imgs["right"])
    torch.manual_seed(291)
    noise = torch.randn_like(imgs["left"])
    rows = []
    levels = np.sqrt(1/d.alphas_cumprod-1)
    for target in (.1, 1., 2.):
        j = int(np.abs(levels-target).argmin())
        for label, x in imgs.items():
            q = d.q_sample(x, torch.full((len(x),), j), noise=noise)
            logits = torch.cat([clf(batch, torch.full((len(batch),), d.timestep_map[j]))[:, :2]
                                for batch in q.split(12)])
            penalty = -np.log(4)-F.log_softmax(logits, 1).sum(1)
            rows.append(dict(classifier=cid, sigma=levels[j], t=d.timestep_map[j], case=label,
                             n=len(x), median_penalty=penalty.median().item(),
                             mean_penalty=penalty.mean().item()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for cid in range(10):
        file = ROOT / "gap/results/source_samples" / f"penalty{cid}.csv"
        if not file.exists():
            scores = evaluate(cid)
            scores.to_csv(file, index=False)
            print(cid, scores.pivot(index="sigma", columns="case", values="median_penalty").round(3))
