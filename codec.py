"""Harmonic strokes <-> small integers.   stroke(t) = sum_k c_k cos(pi k t),  c_k = step_k * integer"""
import math
from lib import *
import os
MODE = os.environ.get("MODE", "mid")
def basis(H, n, dev, ts=None):
    t = torch.linspace(0, 1, n, device=dev) if ts is None else ts
    if MODE == "string": return torch.stack([1 - 0 * t, t] + [torch.sin(math.pi * k * t) for k in range(1, H - 1)])       # start, chord, vibration modes
    if MODE == "ends": return torch.stack([1 - t, t] + [torch.sin(math.pi * k * t) for k in range(1, H - 1)])            # start, end, vibration modes
    if MODE == "mid": return torch.stack([1 - 0 * t, t - .5] + [torch.sin(math.pi * k * t) for k in range(1, H - 1)])
    return torch.cos(math.pi * torch.arange(H, device=dev)[:, None] * t[None])
def analyse(X, H):
    B = basis(H, X.shape[-2], X.device); G = torch.linalg.solve(B @ B.T, B); return torch.einsum("hp,...pd->...hd", G, X)     # least squares fit on the 24 points
def synth(c, n=P): return torch.einsum("hp,...hd->...pd", basis(c.shape[-2], n, c.device), c)
def shrink(H, dev, p): return (torch.arange(H, device=dev).float() - 1).clamp_min(1)[:, None] ** p if p else 1.
def quant(c, step, lim=16): return (c / step).round().clamp(-lim, lim - 1)
def entropy(q, M):
    """adaptive-coder estimate, bits per stroke: one histogram per (harmonic, axis)"""
    v = q[M]; b = 0
    for h in range(v.shape[1]):
        for a in range(2): p = torch.bincount((v[:, h, a] + 40).long(), minlength=80).double(); p = p / p.sum(); b += float(-(p[p > 0] * p[p > 0].log2()).sum())
    return b
