"""Tune the integer constants of all figures together, through the complete algorithm (fit -> choose -> draw -> recognise + distance).
python3 refine.py tag cats K steps dev [lambda] [init]  -> runs/figs_{tag}_{K}.pt"""
import sys, time, glob
from figs import *; from codec import *; from judge import Judge; from choose import greedy
class Bank:
    """drawings on the GPU; draws random prefixes without leaving it"""
    def __init__(s, cats, dev, split="train", n=20000, start=0):
        z = [cached(c, split, n, start) for c in cats]; s.X = torch.cat([a for a, _ in z]).to(dev); s.M = torch.cat([b for _, b in z]).to(dev); s.y = torch.cat([torch.full((len(a),), CATS.index(c)) for (a, _), c in zip(z, cats)]).to(dev)
        m = s.M[..., None, None]; hi = torch.where(m, s.X, s.X.new_tensor(-1e9)).amax((1, 2)); lo = torch.where(m, s.X, s.X.new_tensor(1e9)).amin((1, 2)); s.size = (hi - lo).amax(-1); s.L = torch.linalg.norm(s.X[:, :, 1:] - s.X[:, :, :-1], dim=-1).sum(-1) * s.M
    def batch(s, i, f, boundary=None):
        """f: ink share. boundary: bool mask, cut at the end of the stroke instead (pen up)"""
        class B: pass
        b = B(); X, M, L = s.X[i], s.M[i], s.L[i]; tot = L.sum(1, keepdim=True); tgt = f[:, None] * tot; cum = L.cumsum(1); before = cum - L; full = M & (cum <= tgt * 1.0001 + 1e-6); part = M & ~full & (before < tgt - .02 * tot)
        u = ((tgt - before) / L.clamp_min(1e-9)).clamp(0, 1); first = torch.zeros_like(M); first[:, 0] = True; none = ~(full | part).any(1); part = part | (first & none[:, None]); u = torch.where(first & none[:, None], u.clamp_min(.1), u)
        if boundary is not None: q = part & boundary[:, None]; last = (M.sum(1, keepdim=True) - 1) == torch.arange(SMAX, device=M.device)[None]; keep = q & last & (M.sum(1, keepdim=True) > 1); full = full | (q & ~last); part = part & ~q & ~keep; e = ~(full | part).any(1); full = full | (first & e[:, None])
        t = torch.linspace(0, 1, Q, device=X.device)[None, None] * torch.where(part, u, torch.ones_like(u))[..., None] * (P - 1); j = t.floor().long().clamp(max=P - 2); w = (t - j)[..., None]; g = lambda k: X.gather(2, k[..., None].expand(-1, -1, -1, 2)); O = g(j) * (1 - w) + g(j + 1) * w
        b.MO = full | part; b.O = O * b.MO[..., None, None]; b.D = part.any(1); b.X, b.M, b.y, b.size, b.fr = X, M, s.y[i], s.size[i], f; return b
LIM = (5, 5) if os.environ.get('KIND') == 'A' else (16, 15)
STR = float(os.environ.get('STR', 1))            # weight of the stroke-balanced distance
def rnd(x): return x + (x.round() - x).detach()
class Model:
    def __init__(s, th, MT, bias, step, H): s.th, s.MT, s.bias, s.step, s.H = th, MT, bias, step, H
    def T(s, q=True): return synth((rnd(s.th) if q else s.th).clamp(-LIM[0], LIM[1]) * s.step)
def losses(b, k, T, MT, pa, ti, J, o, ar=None):
    ar = torch.arange(len(k), device=k.device) if ar is None else ar; G, MG = draw(T[k], MT[k], pa[ar, k], ti[ar, k], b.O[ar], b.MO[ar], b.D[ar], o); X = torch.cat([b.O[ar], G], 1); M = torch.cat([b.MO[ar], MG], 1)
    lp = [torch.log_softmax(j.n(pic(j.kind, X, M)), 1).gather(1, b.y[ar][:, None])[:, 0] for j in J]; c1, c2 = distances(X, M, SMAX, b.X[ar], b.M[ar]); return lp, (c1 + STR * c2) / b.size[ar]
from judge import pic
@torch.no_grad()
def validate(m, o, bank, J, n=3000, seed=1):
    g = torch.Generator(device=bank.X.device); g.manual_seed(seed); i = torch.randint(0, len(bank.X), (n,), generator=g, device=bank.X.device); f = torch.tensor(FRACS, device=i.device).repeat(n // 3 + 1)[:n]; T = m.T(); r = []
    for a in torch.arange(n, device=i.device).split(500 if len(m.th) < 200 else 150):
        b = bank.batch(i[a], f[a]); C, pa, ti = fit(T, m.MT, b.O, b.MO, b.D, o); k = (C + m.bias).argmin(1); lp, cd = losses(b, k, T, m.MT, pa, ti, J, o); r.append(torch.stack([*[1 - l.exp() for l in lp], cd], 1))
    r = torch.cat(r); return [[round(float(r[f == q, c].mean()), 3) for q in FRACS] for c in range(r.shape[1])]
def bits(m):
    q = m.th.round()[m.MT].long(); return entropy(q, torch.ones(len(q), dtype=torch.bool, device=q.device)) * len(q)
if __name__ == "__main__":
    tag, cats, K, steps, dev = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; lam = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-3; cats = {"3": CAT3, "10": CATS}.get(cats, cats.split(",")); torch.manual_seed(0)
    J = [Judge(k, dev) for k in ("fast", "fast3", "fast4")]; [p.requires_grad_(False) for j in J for p in j.n.parameters()]; JV = [Judge("search", dev)]; o = Opt(form="ridge", sig=float(os.environ.get('SIG', os.environ.get('STEP', .08))), warp=0, wpow=0); KAP = int(os.environ.get('KAP', 1)); o.sig = float(os.environ.get('SIG', .08)); step, H = o.sig / KAP ** .5, 6
    d = [torch.load(f) for f in sorted(glob.glob(f"runs/tab_{sys.argv[7] if len(sys.argv) > 7 else 'p3'}_?.pt"))]; C, L = [torch.cat([a[k] for a in d], 1).to(dev) for k in "CL"]; q, MT = [torch.cat([a[k] for a in d]).to(dev) for k in ("q", "MT")]; keep = [CATS.index(c) for c in cats]
    yy = d[0]['y'].to(dev); row = sum(yy == c for c in keep) > 0; tabc = {'p3': CAT3, 'p10': CATS}[sys.argv[7] if len(sys.argv) > 7 else 'p3']; yT = torch.tensor([CATS.index(c) for c in tabc], device=dev)[torch.cat([a['yT'] for a in d]).to(dev)]; col = torch.nonzero(sum(yT == c for c in keep) > 0)[:, 0]; K0 = min(int(K * 1.3 + 1), len(col)); S, _, tr = greedy(C[row][:, col], L[row][:, col], K0, swaps=1 if K < 40 else 0, cost=(MT[col].sum(1).float() + 1) ** float(os.environ.get('BYTEPOW', .5))); S = col[S]; yT = yT[S]; del C, L; torch.cuda.empty_cache()
    import codec; keep_mode = codec.MODE; codec.MODE = 'mid'; q0 = synth(q.float() * .065); codec.MODE = keep_mode; H = int(os.environ.get('H', 6)); q = analyse(q0, H) / step; m = Model(q[S].clone().requires_grad_(True), MT[S], torch.zeros(K0, device=dev, requires_grad=True), step, H); bank, bv = Bank(cats, dev), Bank(cats, dev, "valid", 2500)
    yk = yT; ANC = float(os.environ.get('ANC', 0)); PW = float(os.environ.get('PW', .08)); th0 = q[S].clone().clamp(-LIM[0], LIM[1]); NXW = float(os.environ.get('NXW', 0)); BI = float(os.environ.get('BIAS', 0)); TAU, TAU2, AUX = [float(v) for v in os.environ.get('HP', '.1,.5,.1').split(',')]
    opt = torch.optim.Adam([dict(params=[m.th], lr=.03), dict(params=[m.bias], lr=.01 * BI)], betas=(.9, .99)); t0 = time.time(); B = 1024 if K < 200 else 512; kpow = (torch.arange(H, device=dev) > 2).float()[:, None]
    print("start", validate(m, o, bv, J + JV), "bytes", round(bits(m) / 8), flush=True)
    for t in range(steps):
        lr = min(1, t / 50) * (.5 + .5 * math.cos(math.pi * t / steps)) + .02; opt.param_groups[0]["lr"] = .03 * lr; opt.param_groups[1]["lr"] = .01 * lr * BI
        i = torch.randint(0, len(bank.X), (B,), device=dev); f = torch.tensor(FRACS, device=dev)[torch.randint(0, 3, (B,), device=dev)] + torch.randn(B, device=dev) * .06; b = bank.batch(i, f, torch.rand(B, device=dev) < .4)
        C, pa, ti = fit(m.T(), m.MT, b.O, b.MO, b.D, o); c, k = (C + m.bias).topk(min(3, K), 1, largest=False); w = torch.softmax(-c / TAU, 1); ar = torch.arange(B, device=dev)[:, None].expand_as(k)
        use = (w > .03).flatten(); lp, cd = losses(b, k.flatten()[use], m.T(), m.MT, pa, ti, J, o, ar.flatten()[use]); ll = sum(1 - l.exp() - PW * l for l in lp) / 3 + 4 * cd
        aux = -(torch.logsumexp((-(C + m.bias) / TAU2).masked_fill(yk[None] != b.y[:, None], -1e4), 1) - torch.logsumexp(-(C + m.bias) / TAU2, 1)).clamp(-20, 20).mean()
        nb = b.MO.sum(1); has = ~b.D & (nb < b.M.sum(1)); ai = ar.flatten()[use]; kk = k.flatten()[use]; h2 = has[ai]; nxt = torch.zeros((), device=dev)
        if NXW and h2.any():
            ai, kk = ai[h2], kk[h2]; ww = w.flatten()[use][h2]; ex = m.MT[kk, nb[ai].clamp(max=SMAX - 1)]; TT = m.T(); g1 = sub(TT[kk, nb[ai].clamp(max=SMAX - 1)]) * pa[ai, kk][:, None, :2] + pa[ai, kk][:, None, 2:]; h1 = sub(b.X[ai, nb[ai].clamp(max=SMAX - 1)])
            D_ = ((g1[:, :, None] - h1[:, None]) ** 2).sum(-1).add(1e-8).sqrt(); nxt = (ww * ((D_.amin(1).mean(1) + D_.amin(2).mean(1)) / 2 / b.size[ai]).clamp(max=1.) * ex).sum() / B
        loss = NXW * nxt + AUX * aux + (w.flatten()[use] * ll).sum() / B + ANC * ((m.th - th0) ** 2)[m.MT].mean() + lam * (1 + m.th.abs()).log()[m.MT].sum() / m.MT.sum(); opt.zero_grad(); loss.backward(); m.th.grad.nan_to_num_(0, 0, 0); opt.step()
        if t in (steps // 3, steps // 2) and len(m.th) > K:
            with torch.no_grad():
                n_ = 6000; ii = torch.randint(0, len(bank.X), (n_,), device=dev); T_ = m.T(); los, pick = [], []
                for a in torch.arange(n_, device=dev).split(1000 if K < 200 else 200):
                    b = bank.batch(ii[a], torch.tensor(FRACS, device=dev)[a % 3]); C, pa, ti = fit(T_, m.MT, b.O, b.MO, b.D, o); k = (C + m.bias).topk(2, 1, largest=False)[1]; e = []
                    for z in (0, 1): lp, cd = losses(b, k[:, z], T_, m.MT, pa, ti, J[:1], o); e.append((1 - lp[0].exp() + 4 * cd).nan_to_num(9.))
                    los.append(torch.stack(e, 1)); pick.append(k[:, 0])
                los, pick = torch.cat(los), torch.cat(pick); value = torch.zeros(len(m.th), device=dev).index_add_(0, pick, los[:, 1] - los[:, 0]); keep_n = K if t == steps // 2 else (K + len(m.th)) // 2; al = value.topk(keep_n)[1].sort()[0]
            m = Model(m.th.detach()[al].requires_grad_(True), m.MT[al], m.bias.detach()[al].requires_grad_(True), step, H); yk = yk[al]; th0 = th0[al]; opt = torch.optim.Adam([dict(params=[m.th], lr=.03), dict(params=[m.bias], lr=.01 * BI)], betas=(.9, .99))
        if t % (steps // 5) == steps // 5 - 1: print(t + 1, round(float(loss), 4), validate(m, o, bv, J[:1] + JV), "bytes", round(bits(m) / 8), round(time.time() - t0), "s", flush=True)
    torch.save(dict(th0=th0.cpu(), th=m.th.detach().round().clamp(-LIM[0], LIM[1]).cpu(), MT=m.MT.cpu(), bias=m.bias.detach().cpu(), step=step, sig=o.sig, H=H), f"runs/figs_{tag}_{K}{os.environ.get('SUF', '')}.pt")
