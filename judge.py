"""Train a recogniser: 10 classes + 'junk' (damaged or unfinished drawings).
python3 judge.py search 0 cuda:2   -> used while searching programs
python3 judge.py final  1 cuda:3   -> different data half, seed, architecture and picture size; touched only for reporting"""
import sys, torch, torch.nn as nn, torch.nn.functional as F
from lib import *
def net(kind, nout=len(CATS) + 1):
    def b(i, o, s): return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
    if kind.startswith("fast"):
        c = lambda i, o, s: nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        return nn.Sequential(nn.Sequential(c(1, 24, 1), c(24, 48, 2), c(48, 48, 1), c(48, 96, 2), c(96, 96, 1), c(96, 160, 2), nn.Flatten()), nn.Sequential(nn.Dropout(.3), nn.Linear(160 * 16, 128), nn.ReLU()), nn.Linear(128, nout))
    w = (32, 64, 128, 192) if kind == "search" else (24, 48, 96, 128, 256)
    body = nn.Sequential(*[b(a, c, 2 if i else 1) for i, (a, c) in enumerate(zip((1,) + w[:-1], w))], nn.AdaptiveAvgPool2d(2 if kind == "search" else 1), nn.Flatten())
    return nn.Sequential(body, nn.Sequential(nn.Dropout(.2), nn.Linear(w[-1] * (4 if kind == "search" else 1), 128), nn.ReLU()), nn.Linear(128, nout))
RES = dict(search=40, final=56)
def pic(kind, x, m, width=.035): return raster_fast(x, m, 32, .75 * width / .035) if kind.startswith("fast") else raster(x, m, RES[kind], width)
JUNK = len(CATS)
def junk(X, M):
    """six ways of ruining drawings, all made from real strokes"""
    n = len(X); X = X.clone(); M = M.clone(); X = normalise(X, M); dev = X.device; kind = torch.randint(0, 6, (n,), device=dev)
    ns = M.sum(1); idx = torch.arange(SMAX, device=dev)[None]
    # 0: unfinished, 1: strokes thrown to random places, 2: strokes from another drawing mixed in, 3: random sizes, 4: extra scribbles, 5: each stroke randomly rotated/flipped
    L = torch.linalg.norm(X[:, :, 1:] - X[:, :, :-1], dim=-1).sum(-1) * M; cum = L.cumsum(1) / L.sum(1, keepdim=True).clamp_min(1e-6)
    k = kind == 0; keep = (cum - L / L.sum(1, keepdim=True).clamp_min(1e-6)) < (.15 + .4 * torch.rand(n, 1, device=dev)); M[k] = (M & keep)[k]
    k = kind == 1; X[k] += (torch.randn(n, SMAX, 1, 2, device=dev) * .25)[k]
    p = torch.randperm(n, device=dev); swap = torch.rand(n, SMAX, device=dev) < .5; k = (kind == 2)
    X2 = torch.where(swap[..., None, None], X[p], X); M2 = torch.where(swap, M[p], M); X[k] = X2[k]; M[k] = M2[k]
    c = X.mean(2, keepdim=True); k = kind == 3; X[k] = (c + (X - c) * torch.exp(torch.randn(n, SMAX, 1, 1, device=dev) * .8))[k]
    ex = torch.cumsum(torch.randn(n, SMAX, P, 2, device=dev) * .06, 2) + torch.rand(n, SMAX, 1, 2, device=dev) - .5; k = (kind == 4)
    nex = torch.randint(1, 5, (n, 1), device=dev); add = (idx >= ns[:, None]) & (idx < ns[:, None] + nex); X[k] = torch.where(add[..., None, None], ex, X)[k]; M[k] = (M | add)[k]
    a = torch.rand(n, SMAX, 1, 1, device=dev) * 6.283; d = X - c; R = torch.cat([d[..., :1] * a.cos() - d[..., 1:] * a.sin(), d[..., :1] * a.sin() + d[..., 1:] * a.cos()], -1)
    k = kind == 5; X[k] = (c + R)[k]
    M[M.sum(1) == 0, 0] = True
    return X, M
class Judge:
    def __init__(s, kind, dev):
        s.kind, s.dev = kind, dev; s.n = net(kind).to(dev); s.n.load_state_dict(torch.load(f"{HERE}/runs/judge_{kind}.pt", map_location=dev)); s.n.eval()
    @torch.no_grad()
    def __call__(s, X, M, chunk=256):
        """log-probabilities and 128 features"""
        lp, fe = [], []
        for a in range(0, len(X), chunk):
            f = s.n[1](s.n[0](pic(s.kind, X[a:a + chunk].to(s.dev), M[a:a + chunk].to(s.dev)))); fe.append(f); lp.append(F.log_softmax(s.n[2](f), 1))
        return torch.cat(lp), torch.cat(fe)
if __name__ == "__main__":
    kind, seed, dev = sys.argv[1], int(sys.argv[2]), sys.argv[3]; torch.manual_seed(seed)
    Xs, Ms, ys = [], [], []; n = 20000
    for i, c in enumerate(CATS):
        X, M = cached(c, "train", n, 0 if kind == "search" else 30000 if kind == "final" else 45000 - 7000 * seed); Xs.append(X); Ms.append(M); ys.append(torch.full((len(X),), i))
    X, M, y = torch.cat(Xs).to(dev), torch.cat(Ms).to(dev), torch.cat(ys).to(dev)
    V = [cached(c, "valid", 1000) for c in CATS]; Xv, Mv = torch.cat([v[0] for v in V]).to(dev), torch.cat([v[1] for v in V]).to(dev); yv = torch.cat([torch.full((len(v[0]),), i) for i, v in enumerate(V)]).to(dev)
    f = net(kind).to(dev); opt = torch.optim.AdamW(f.parameters(), 2e-3, weight_decay=1e-2); steps = 9000; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for t in range(steps):
        i = torch.randint(0, len(X), (512,), device=dev); x, m, yy = X[i].clone(), M[i].clone(), y[i].clone()
        q = 192; x[:q], m[:q] = junk(x[:q], m[:q]); yy[:q] = JUNK
        # small random stretch / tilt so the judge does not care about exact proportions
        a = torch.randn(len(x), 1, 1, device=dev) * .12; s = torch.exp(torch.randn(len(x), 1, 1, 2, device=dev) * .12); x = x * s; x = torch.stack([x[..., 0] - a * x[..., 1], x[..., 1] + a * x[..., 0]], -1)
        loss = F.cross_entropy(f(pic(kind, x, m, float(torch.empty(1).uniform_(.027, .045)))), yy, label_smoothing=.05)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if t % 1500 == 1499: print(t + 1, float(loss), flush=True)
    f.eval(); torch.save(f.state_dict(), f"{HERE}/runs/judge_{kind}.pt"); J = Judge(kind, dev)
    lp, _ = J(Xv, Mv); print("real valid acc per class", [round(float((lp.argmax(1) == yv)[yv == k].float().mean()), 3) for k in range(10)], "called junk", float((lp.argmax(1) == JUNK).float().mean()))
    Xj, Mj = junk(Xv, Mv); lp, _ = J(Xj, Mj); print("junk caught", float((lp.argmax(1) == JUNK).float().mean()))
