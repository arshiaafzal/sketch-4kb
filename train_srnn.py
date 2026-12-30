"""Baseline: Sketch-RNN (decoder-only LSTM + 20 Gaussians, as in the paper) trained label-free on a mix of categories.  python3 train_srnn.py mix3 512 minutes dev"""
import sys, time, math, torch.nn as nn, torch.nn.functional as F
from lib import *
name, units, minutes, dev = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; cats = {"mix3": CAT3, "mix10": CATS}[name]; torch.manual_seed(0); T = 130
def seqs(split):
    out = []
    for c in cats:
        for s in np.load(f"data/{c}.npz", encoding="latin1", allow_pickle=True)[split]:
            if len(s) <= T: out.append(s)
    L = torch.tensor([len(s) for s in out]); A = torch.zeros(len(out), T, 3, dtype=torch.float32)
    for i, s in enumerate(out): A[i, :len(s)] = torch.from_numpy(s.astype(np.float32))
    return A, L
A, L = seqs("train"); V, VL = seqs("valid"); scale = float(torch.cat([a[:l, :2].flatten() for a, l in zip(A[:20000], L[:20000])]).std()); print(len(A), "drawings, scale", scale, flush=True); A, L, V, VL = [z.to(dev) for z in (A, L, V, VL)]
class Net(nn.Module):
    def __init__(s): super().__init__(); s.l = nn.LSTM(5, units, batch_first=True); s.o = nn.Linear(units, 123); s.d = nn.Dropout(.1); s.l.bias_hh_l0.data[units:2 * units] = 1.
    def forward(s, x): return s.o(s.d(s.l(x)[0]))
def five(a, l):
    n = len(a); x = torch.zeros(n, T + 2, 5, device=dev); x[:, 0, 2] = 1; i = torch.arange(T, device=dev)[None]; m = i < l[:, None]; x[:, 1:T + 1, :2] = a[..., :2] / scale * m[..., None]; x[:, 1:T + 1, 2] = (1 - a[..., 2]) * m; x[:, 1:T + 1, 3] = a[..., 2] * m; x[torch.arange(n), l + 1] = torch.tensor([0, 0, 0, 0, 1.], device=dev); return x, l
def loss(z, y, l):
    pen, (pi, mx, my, sx, sy, co) = z[..., :3], z[..., 3:].chunk(6, -1); i = torch.arange(y.shape[1], device=dev)[None]; m = (i < l[:, None]).float(); me = (i <= l[:, None]).float(); r = torch.tanh(co) * .99
    a, b = (y[..., :1] - mx) / sx.exp(), (y[..., 1:2] - my) / sy.exp(); q = 1 - r * r; lp = -(a * a + b * b - 2 * r * a * b) / (2 * q) - sx - sy - .5 * q.log() - math.log(2 * math.pi); g = -torch.logsumexp(torch.log_softmax(pi, -1) + lp, -1); p = F.cross_entropy(pen.transpose(1, 2), y[..., 2:].argmax(-1), reduction="none")
    return ((g * m).sum() + (p * me).sum()) / me.sum()
net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3); t0 = time.time(); k = 0
def save(): 
    sd = net.state_dict(); torch.save(dict(sd={a: b.cpu() for a, b in sd.items()}, scale=scale, units=units), f"runs/srnn_{name}.pt")
while True:
    fr = (time.time() - t0) / 60 / minutes
    if fr >= 1: break
    for g in opt.param_groups: g["lr"] = 1e-3 * (.5 + .5 * math.cos(math.pi * fr)) + 1e-5
    i = torch.randint(0, len(A), (512,), device=dev); l = L[i]; mx = int(l.max()); x, l = five(A[i], l); x[..., :2] *= 1 + .15 * (2 * torch.rand(len(x), 1, 2, device=dev) - 1); x = x[:, :mx + 2]; e = loss(net(x[:, :-1]), x[:, 1:], l); opt.zero_grad(); e.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); k += 1
    if k % 2000 == 0:
        net.eval()
        with torch.no_grad(): v = np.mean([float(loss(net(z[:, :-1]), z[:, 1:], q)) for z, q in [five(V[a:a + 500], VL[a:a + 500]) for a in range(0, len(V), 500)]])
        net.train(); print(k, "train", round(float(e), 4), "valid", round(v, 4), round(time.time() - t0), "s", flush=True); save()
save(); print("done", k)
