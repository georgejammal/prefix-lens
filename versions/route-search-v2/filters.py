"""Small signed depth filters, with a shared data-dependent gate on the time axis.
Uses raw block outputs only. Neither J++ nor a task label is used by this module.
"""

import torch
from torch import nn
from torch.nn import functional as F
from methods import rms
from pooling import order

H = 8
P = 24
K = 16
F_COUNT = 8


def inputs(x, extra):
    """x is the raw [layer,token,width] archive. Sample the entire prefix on a grid."""
    L, T, D = x.shape
    device = x.device
    ix = torch.linspace(0, L - 1, K, device=device).round().long()
    pos = torch.linspace(0, T - 2, min(T - 1, P), device=device).round().long()
    z = rms(x[ix].float().transpose(0, 1))
    source = torch.cat([z[pos], z[-1:].expand(len(pos), -1, -1)], 1)
    lag = (T - 1 - pos).float()
    # Fixed cheap summaries let one gate transfer to another model width or length.
    sim = (z[pos] * z[-1]).mean((1, 2))
    change = (z[pos, 1:] - z[pos, :-1]).square().mean((1, 2)).sqrt()

    def scale(y):
        return ((y - y.mean()) / (y.std(unbiased=False) + 0.0001)).clamp(-3, 3)

    a = extra["last"].float()
    b = extra["vnorm"].float()
    features = torch.stack(
        [
            torch.ones_like(lag),
            scale(lag.log()),
            scale(sim),
            scale(change),
            scale((a[:, :, pos].mean((0, 1)) + 1e-10).log()),
            scale((a[:, :, pos].amax((0, 1)) + 1e-10).log()),
            scale(((a * b)[:, :, pos].mean((0, 1)) + 1e-10).log()),
            scale(
                extra["write"][:, pos]
                .float()
                .norm(dim=-1)
                .mean(0)
                .clamp_min(1e-10)
                .log()
            ),
        ],
        -1,
    )
    return source, features, pos


class Filters(nn.Module):
    def __init__(self, native=True):
        super().__init__()
        self.native = native
        self.kernel = nn.Parameter(torch.zeros(H, 2, K))
        self.gate = nn.Parameter(torch.zeros(H, F_COUNT))
        # Eight depth pairs span a late and a mid-depth template, without a task label.
        at = torch.tensor(
            [[3, 8], [5, 10], [7, 12], [9, 13], [11, 14], [13, 15], [7, 14], [12, 9]]
        )
        base = torch.exp(-0.5 * ((torch.arange(K) - at[:, :, None]) / 0.65).square())
        self.register_buffer("base", base / base.sum(-1, keepdim=True))
        self.register_buffer(
            "log_odds", torch.tensor([-1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 1.0, 1.0])
        )

    def forward(self, features):
        f = features if self.native else features[..., :4]
        s = (f @ self.gate[:, : f.shape[-1]].T + self.log_odds).sigmoid()
        # Signed kernels can remove the contribution of earlier depths. Unit L2
        # is used for stability, while a per-token RMS is applied before decoding.
        kernel = F.normalize(self.base + self.kernel, dim=-1)
        return torch.cat(
            [(1 - s[..., None]) * kernel[:, 0], s[..., None] * kernel[:, 1]], dim=-1
        )

    def penalty(self):
        return self.kernel.square().sum() / H + 0.1 * self.gate.square().sum() / H


def forward_vectors(x, extra, net):
    source, f, pos = inputs(x, extra)
    w = net(f)
    merged = rms(w @ source)
    baseline = rms(x[order(len(x))[:7], -1].float())
    vectors = torch.cat([baseline, merged.flatten(0, 1)])
    assert len(vectors) <= 200 and torch.isfinite(vectors).all()
    return vectors, pos, w


def sampled_logits(w, projected, gram):
    """Exact tied-head logits on the training subset, without storing the whole head."""
    denom = ((w @ gram) * w).sum(-1, keepdim=True)
    return (w @ projected) * denom.clamp_min(1e-8).rsqrt()
