"""Use the supplied pilot verbatim when arch=pilot. Add controlled variants."""
import hashlib
import sys
import zipfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp/gap"
HOME = CACHE / "upload/gap-filling-pilot"
RESULTS = ROOT / "gap/results"
ARCHIVE = ROOT / "gap/gap-filling-pilot.zip"
SHA = "5292a31e381516362f6208a1ec4cd56a3d114e7e3ca9d6bf4f9df89f26f77eae"
if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA:
    raise RuntimeError("Archive mismatch")
with zipfile.ZipFile(ARCHIVE) as z:
    if not HOME.exists():
        z.extractall(HOME.parent)
    for name in ("data.py", "data2.py", "net.py", "clf_lib.py"):
        if z.read(f"gap-filling-pilot/{name}") != (HOME / name).read_bytes():
            raise RuntimeError("Pilot extraction mismatch")
sys.path.insert(0, str(HOME))
import data2  # noqa: F401, E402  installs the coin and slide renderers
import data  # noqa: E402
import net  # noqa: E402
import clf_lib  # noqa: E402

torch.set_num_threads(1)
Pilot = net.UNet


class NoMix(Pilot):
    """Keep zero padding and striding. Remove only the spatial linear branch."""
    def __init__(self, c):
        super().__init__(c)
        # Registered module avoids a lambda in the state. Multiplication by zero
        # is deliberate because pilot adds the linear branch to the residual.
        self.mix = Zero()


class Zero(nn.Module):
    def forward(self, x):
        return x * 0


class CylinderConv(nn.Conv2d):
    """Wrap x only. Keep y boundaries to preserve the pilot's y distribution."""
    def forward(self, x):
        radius = self.dilation[1]
        padded = F.pad(x, (radius, radius, 0, 0), mode="circular")
        return F.conv2d(padded, self.weight, self.bias, padding=(1, 0), dilation=self.dilation)


class Horizontal(Pilot):
    """Unit x stride, dilated x kernels, y-only bottleneck mixing."""
    def __init__(self, c=16, coordinate=False):
        super().__init__(c)
        self.mix = nn.Linear(4, 4)
        self.absolute = nn.Parameter(torch.zeros(1, c, 1, 1))
        coord = torch.linspace(-1., 1., 16) if coordinate else torch.zeros(16)
        self.register_buffer("xpos", coord.view(1, 1, 1, 16))
        for name, layer in self.named_modules():
            if isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3):
                layer.__class__ = CylinderConv
                layer.dilation = (1, dict(d2=2, m=4, m2=4, u2=2).get(name.split(".")[0], 1))

    def forward(self, x, ls, c):
        t = ls[:, None] * self.f[None] * 3
        e = F.silu(self.te(torch.cat([t.sin(), t.cos()], 1)) + self.ce(c))
        a = self.d1(self.i(x) + self.xpos * self.absolute, e)
        b = self.d2(F.avg_pool2d(a, (2, 1)), e)
        h = self.m(F.avg_pool2d(b, (2, 1)), e)
        h = self.m2(h + self.mix(h.transpose(2, 3)).transpose(2, 3), e)
        u = self.u2(torch.cat([F.interpolate(h, scale_factor=(2, 1)), b], 1), e)
        u = self.u1(torch.cat([F.interpolate(u, scale_factor=(2, 1)), a], 1), e)
        return self.o(u)


def build(arch):
    if arch == "pilot":
        return Pilot()
    if arch == "nomix":
        return NoMix(20)
    if arch in ("torus", "coord"):
        return Horizontal(16, coordinate=arch == "coord").to(memory_format=torch.channels_last)
    raise ValueError(arch)


def path(arch, name, seed):
    return CACHE / "ck" / f"{arch}_{name}_{seed}.pt"


def model(arch, name, seed):
    m = build(arch)
    m.load_state_dict(torch.load(path(arch, name, seed), weights_only=True))
    return m.eval().requires_grad_(False)


def train(arch, name, seed, steps=2000, n=6000):
    out = path(arch, name, seed)
    out.parent.mkdir(exist_ok=True, parents=True)
    if out.exists():
        raise FileExistsError(out)
    net.UNet = lambda c: build(arch)
    try:
        m = net.train(name, steps, seed, n=n, log=True)
    finally:
        net.UNet = Pilot
    if not all(torch.isfinite(w).all() for w in m.parameters()):
        raise RuntimeError(f"nonfinite weights {out}")
    torch.save(m.state_dict(), out.with_suffix(".writing"))
    out.with_suffix(".writing").replace(out)
    return m.eval().requires_grad_(False)
