"""Forward-only diagnostic. No reverse-step, template-judging or sampling imports."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from halfway.learn import models
from halfway.protocol import ARMS, base, classifiers, net, render

NPROBE = 128
LEVELS = (.5, 1., 2.)
FEATURES = ("response", "direct", "geometry", "prior")


def dot(x, y):
    return (x*y).flatten(1).sum(1)


def cosine(x, y):
    """Use fp64 for norms of very small gradients. Log zeros separately."""
    a, b = x.double(), y.double()
    scale = dot(a, a).sqrt()*dot(b, b).sqrt()
    return torch.where(scale > 0, dot(a, b)/scale, 0.)


def directions(task, seed, n=NPROBE):
    rng = np.random.default_rng(41000+seed)
    a, b = rng.random((2, n))

    def at(z):
        assert 0 <= z <= .2 or .8 <= z <= 1
        imgs = render(task, np.full(n, z), a, b)
        return torch.from_numpy(imgs)[:, None]

    low, high = at(.2), at(.8)
    return [(low, low-at(.05), high-low), (high, high-at(.95), low-high)]


def reward(y, guides, arm, time, sigma):
    """Per example. Log probabilities, with the original order of operations."""
    if sigma is not None:
        y = y/(sigma*sigma+net.SD**2)**.5
    k = 3 if arm == "reject" else 2
    return sum(F.log_softmax(m(y, time)[:, :k], 1)[:, :2].sum(1)
               for m in guides)/len(guides)


def setup(den, diff, clean, noise, sigma):
    if diff is None:
        y = (clean+sigma*noise).requires_grad_()
        s = torch.full((len(clean),), sigma)
        time = s.log()/4
        pred = net.den(den, y, s, torch.full((len(clean),), 2))
        return y, pred, time, 1., sigma
    levels = np.sqrt((1/diff.alphas_cumprod-1)/3)
    i = int(np.argmin(abs(levels-sigma)))
    steps = torch.full((len(clean),), i)
    time = torch.full_like(steps, diff.timestep_map[i])
    y = diff.q_sample(clean, steps, noise=noise).requires_grad_()
    info = diff.p_mean_variance(den, y, steps, clip_denoised=True, model_kwargs={})
    return y, info["pred_xstart"], time, info["variance"].detach(), float(levels[i])


def probe_model(method, task, seed):
    folder = base(method, task, seed)
    dest = folder/"directions.csv.gz"
    if dest.exists():
        return
    if list(folder.glob("*.npz")):
        raise RuntimeError("Forward diagnostic must precede halfway draws")
    den, cl, diff = models(method, task, seed)
    side_images = directions(task, seed)
    rng = torch.Generator().manual_seed(42000+seed)
    rows = []
    channels = 1 if diff is None else 3
    for level in LEVELS:
        noise = torch.randn(NPROBE, channels, 16, 16, generator=rng)
        for side, triplet in enumerate(side_images):
            imgs = [array.expand(-1, channels, -1, -1).contiguous() for array in triplet]
            for i in range(0, NPROBE, 32):
                x, u, chord = [array[i:i+32] for array in imgs]
                y, pred, time, v, effective = setup(den, diff, x, noise[i:i+32], level)
                jt = torch.autograd.grad((pred*u).sum(), y)[0]
                assert torch.isfinite(jt).all()
                common = dict(method=method, task=task, seed=seed, side=side, sigma=level,
                              effective_sigma=effective, index=np.arange(i, i+len(x)),
                              geometry=cosine(chord, u).numpy(),
                              prior=cosine(pred.detach()-x, u).numpy(),
                              tangent_norm=dot(u, u).sqrt().numpy(),
                              sensitivity=dot(jt, jt).sqrt().numpy())
                for arm in ARMS[1:]:
                    nets = cl["binary" if arm == "binary" else "reject"]
                    groups = [(-1, nets)] if diff is None else [
                        (cid, [m]) for cid, m in zip(classifiers(seed), nets, strict=True)]
                    for cid, ensemble in groups:
                        ll = reward(y, ensemble, arm, time, level if diff is None else None)
                        g = torch.autograd.grad(ll.sum(), y)[0]*v
                        assert torch.isfinite(g).all()
                        rows.append(pd.DataFrame(dict(
                            **common, arm=arm, cid=cid, direct=cosine(g, u).numpy(),
                            response=cosine(g, jt).numpy(), reward=ll.detach().numpy(),
                            g_norm=dot(g.double(), g.double()).sqrt().numpy())))
    table = pd.concat(rows, ignore_index=True)
    assert np.isfinite(table.select_dtypes("number")).all().all()
    assert len(table) == 2*NPROBE*len(LEVELS)*3*(1 if method == "pilot" else 3)
    temp = dest.with_suffix(".pending")
    table.to_csv(temp, index=False, float_format="%.12g", compression=dict(method="gzip", mtime=0))
    temp.replace(dest)
    print("Measured", method, task, seed, "before drawing", flush=True)


def derivative_test():
    """Gradient direction against a central difference at a smooth double-precision net."""
    from halfway.protocol import broken
    torch.manual_seed(117)
    den = net.UNet().double().eval().requires_grad_(False)
    # The uploaded head is initialized to zero. Make the check nonlinear.
    with torch.no_grad():
        den.o[-1].weight.normal_(0, .01)
    guides = [broken.Clf3(3).double().eval().requires_grad_(False)]
    x, u, _ = directions("length", 0, 6)[0]
    y = (x.double()+torch.randn_like(x, dtype=torch.float64)).requires_grad_()
    u = u.double()
    s = torch.ones(len(y), dtype=torch.float64)
    def d(z):
        return net.den(den, z, s, torch.full((len(z),), 2))
    ll = reward(y, guides, "reject", s.log()/4, 1.)
    g = torch.autograd.grad(ll.sum(), y)[0]
    jt = torch.autograd.grad((d(y)*u).sum(), y)[0]
    h = 1.e-4
    with torch.no_grad():
        approx = dot((d(y+h*g)-d(y-h*g))/(2*h), u)
    torch.testing.assert_close(approx, dot(jt, g), atol=1.e-9, rtol=1.e-6)
    assert cosine(g, jt).abs().max() <= 1+1e-10
    print("Max absolute directional derivative error", float((approx-dot(jt, g)).abs().max()))


if __name__ == "__main__":
    derivative_test()
