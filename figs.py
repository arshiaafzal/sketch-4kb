"""Research version (GPU) of the completion algorithm. A figure = ordered harmonic strokes. For every (prefix, figure) pair:
fit the figure to the ink stroke by stroke (closed-form least squares), measure misfit, draw what is still missing, bend it to the human's ink."""
import math
from lib import *
Q = 12
def sub(X, n=Q):  # resample 24-point strokes to n points
    t = torch.linspace(0, P - 1, n, device=X.device); i = t.floor().long().clamp(max=P - 2); u = (t - i)[:, None]; return X[..., i, :] * (1 - u) + X[..., i + 1, :] * u
TS = [1., .85, .7, .55, .4, .25]
def partial(X, ts=TS, n=Q):
    out = []
    for f in ts:
        t = torch.linspace(0, (P - 1) * f, n, device=X.device); i = t.floor().long().clamp(max=P - 2); u = (t - i)[:, None]; out.append(X[..., i, :] * (1 - u) + X[..., i + 1, :] * u)
    return torch.stack(out, -3)           # [...,T,n,2]
def rest(X, ts=TS, n=Q):
    out = []
    for f in ts:
        t = torch.linspace((P - 1) * f, P - 1, n, device=X.device); i = t.floor().long().clamp(max=P - 2); u = (t - i)[:, None]; out.append(X[..., i, :] * (1 - u) + X[..., i + 1, :] * u)
    return torch.stack(out, -3)
class Opt:
    lam = .15; wpow = .5; mu = .05; form = 'like'; sig = .1; nu = 1.; mirror = True; warp = .25; mcost = .02; clampr = .25
    def __init__(s, **k): s.__dict__.update(k)
class Prefix:
    """prefix tensors: strokes [N,S,Q,2], mask, pen-down flag; truth"""
    def __init__(s, X, M, fr, dev, seed=0):
        from multiprocessing import Pool
        s.pre = []; X = X.numpy(); M = M.numpy(); O, MO, D = [], [], []
        for x, m, f in zip(X, M, fr):
            st = [x[k] for k in range(int(m.sum()))]; p, d = cut(st, f); s.pre.append((p, d)); o = np.zeros((SMAX, Q, 2), np.float32); mo = np.zeros(SMAX, bool)
            for k, v in enumerate(p): o[k] = resample(v, Q); mo[k] = True
            O.append(o); MO.append(mo); D.append(d)
        s.O, s.MO, s.D = torch.tensor(np.stack(O), device=dev), torch.tensor(np.stack(MO), device=dev), torch.tensor(D, device=dev)
        s.X, s.M = torch.tensor(X, device=dev), torch.tensor(M, device=dev); s.fr = torch.tensor(fr, device=dev)
        m = s.M[..., None, None]; lo = torch.where(m, s.X, s.X.new_tensor(1e9)).amin((1, 2)); hi = torch.where(m, s.X, s.X.new_tensor(-1e9)).amax((1, 2)); s.size = (hi - lo).amax(-1)
    def __len__(s): return len(s.O)
def fit(Tx, MT, O, MO, D, o, feats=False):
    """all pairs figures (K) x prefixes (N). returns cost [N,K], params (sx,sy,tx,ty) and index of partial position"""
    D = torch.ones_like(D)          # every last stroke may be unfinished; the fit decides
    K, N = len(Tx), len(O); T = sub(Tx); Tp = partial(Tx); n = MO.sum(1); kT = MT.sum(1)
    L = torch.linalg.norm(O[:, :, 1:] - O[:, :, :-1], dim=-1).sum(-1); w = (L / (L * MO).sum(1, keepdim=True).clamp_min(1e-6) + 1e-3) ** o.wpow * MO; last = torch.nn.functional.one_hot(n - 1, SMAX).bool(); pd = last & D[:, None]
    wf = w * ~pd; wl = (w * pd).sum(1)                                    # weights of finished strokes, of the unfinished one
    m1 = O.mean(2); m2 = (O ** 2).mean(2); t1 = T.mean(2); t2 = (T ** 2).mean(2)
    So = torch.einsum("ns,nsd->nd", wf, m1)[:, None]; Soo = torch.einsum("ns,nsd->nd", wf, m2)[:, None]; W = wf.sum(1)[:, None, None]
    St = torch.einsum("ns,ksd->nkd", wf, t1); Stt = torch.einsum("ns,ksd->nkd", wf, t2); Sto = torch.einsum("ns,nspd,kspd->nkd", wf, O, T) / Q
    ol = O[torch.arange(N), n - 1]; Tl = Tp[:, n - 1]                    # [K,N,T,Q,2]
    f = lambda a, b: a[:, :, None] + wl[:, None, None, None] * b
    So, Soo = f(So, ol.mean(1)[:, None, None]), f(Soo, (ol ** 2).mean(1)[:, None, None]); W = W[:, :, None] + wl[:, None, None, None]
    St, Stt, Sto = f(St, Tl.mean(3).transpose(0, 1)), f(Stt, (Tl ** 2).mean(3).transpose(0, 1)), f(Sto, torch.einsum("nqd,kntqd->nktd", ol, Tl) / Q)
    mo, mt = So / W, St / W; vo, vt, c = Soo / W - mo ** 2, Stt / W - mt ** 2, Sto / W - mo * mt       # [N,K,T,2]
    best = None
    for sg in ((1, -1) if o.mirror else (1,)):
        cc = c * torch.tensor([sg, 1.], device=c.device); V = vt.sum(-1, keepdim=True).clamp_min(1e-9); s0 = (cc.sum(-1, keepdim=True) / V).clamp_min(1e-6)
        if o.form == 'ridge':                                               # one scale. score = cov^2/(var+kappa): explained ink variance with a ridge
            cv = cc.sum(-1, keepdim=True).clamp_min(1e-9); s = (cv / (V + o.sig ** 2)).expand_as(cc); size2 = s[..., 0] ** 2; obs = vo.sum(-1); r = obs.expand_as(size2)
            cost = -10 * (cv[..., 0] ** 2 / (V[..., 0] + o.sig ** 2)) / obs.clamp_min(1e-9)
        else:
            s = ((cc + o.lam * V * s0) / (vt + o.lam * V)).clamp_min(1e-6); s = torch.maximum(s, o.clampr * s.amax(-1, keepdim=True))
        if o.form != 'ridge': r = (vo - 2 * s * cc + s * s * vt).sum(-1).clamp_min(0); size2 = (s * s).mean(-1); obs = vo.sum(-1)
        if feats:                                                          # split the misfit into 'shape' (inside strokes) and 'place' (between stroke centres)
            Rw = wf[:, None, None] ; pos = (torch.einsum('ns,nsd->nd', wf, m1 ** 2)[:, None, None] + wl[:, None, None, None] * (ol.mean(1) ** 2)[:, None, None]) / W - mo ** 2
            tl1 = Tl.mean(3).transpose(0, 1); pt_ = (torch.einsum('ns,ksd->nkd', wf, t1 ** 2)[:, :, None] + wl[:, None, None, None] * tl1 ** 2) / W - mt ** 2
            pc = (torch.einsum('ns,nsd,ksd->nkd', wf, m1, t1)[:, :, None] + wl[:, None, None, None] * ol.mean(1)[:, None, None] * tl1) / W - mo * mt
            rp = (pos - 2 * s * torch.tensor([sg, 1.], device=c.device) * pc + s * s * pt_).sum(-1).clamp_min(0)
        if o.form == 'like': cost = r / (2 * o.sig ** 2 * size2) + o.nu * .5 * (size2 / obs.clamp_min(1e-9)).log()      # Gaussian misfit in figure units, with its normaliser
        elif o.form == 'lin': cost = (r + o.nu * o.sig ** 2 * size2) / obs.clamp_min(1e-9) / .1
        elif o.form == 'log': cost = (r / size2 + o.sig ** 2).log() + o.nu * (size2 / obs.clamp_min(1e-9)).log()
        if o.form != 'ridge': cost = cost + o.mu * (s[..., 0] / s[..., 1]).log() ** 2 + (sg < 0) * o.mcost
        s = s * torch.tensor([sg, 1.], device=c.device); par = torch.cat([s, mo - s * mt], -1)
        ex = torch.stack([r / obs.clamp_min(1e-9), (rp if feats else r) / obs.clamp_min(1e-9), size2 / obs.clamp_min(1e-9)], -1)
        if best is None: best = cost, par, ex
        else: q = cost < best[0]; best = torch.where(q, cost, best[0]), torch.where(q[..., None], par, best[1]), torch.where(q[..., None], ex, best[2])
    cost, par, ex = best; ti = torch.where(D[:, None], cost.argmin(2), torch.zeros_like(cost[:, :, 0], dtype=torch.long)); cost = cost.gather(2, ti[..., None])[..., 0]; par = par.gather(2, ti[..., None, None].expand(-1, -1, 1, 4))[:, :, 0]
    bad = kT[None] < n[:, None]; cost = cost.masked_fill(bad, 1e6)
    if feats: ex = ex.gather(2, ti[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]; return cost, par, ti, ex
    return cost, par, ti
def draw(Tx, MT, par, ti, O, MO, D, o):
    """one figure per prefix (all tensors [B,...]) -> new strokes [B,S,Q,2], mask"""
    D = ti > 0                      # position 0 = the stroke is complete
    B = len(Tx); n = MO.sum(1); idx = torch.arange(SMAX, device=Tx.device)[None]; T = sub(Tx); ar = torch.arange(B, device=Tx.device)
    A = lambda t: t * par[:, None, None, :2] + par[:, None, None, 2:]
    pt = partial(Tx[ar, n - 1])[ar, ti]; rt = rest(Tx[ar, n - 1])[ar, ti]
    H = T.clone(); H[ar[D], n[D] - 1] = pt[D]; H = A(H)                 # figure points already matched to ink
    G = T.clone(); G[ar[D], n[D] - 1] = rt[D]; G = A(G); MG = MT & ((idx >= n[:, None]) | (D[:, None] & (idx == n[:, None] - 1)))
    if o.warp:
        g = G.flatten(1, 2); h = H.flatten(1, 2); r = (O - H).flatten(1, 2); m = (MO[..., None].expand(-1, -1, Q)).flatten(1)
        sz = par[:, :2].abs().amax(1)[:, None, None]; d2 = (torch.cdist(g, h) / sz) ** 2; w = torch.exp(-d2 / (2 * o.warp ** 2 * .1)) * m[:, None]; w = w + 1e-9
        big = torch.einsum("bgh,bhd->bgd", w, r) / (w.sum(-1, keepdim=True) + .3); G = (g + big).view_as(G)
    # continue exactly from the pen
    j = ar[D], n[D] - 1; pen = O[ar, n - 1, -1]; off = pen[D] - G[j][:, 0]; u = torch.linspace(1, 0, Q, device=G.device)[None, :, None]; G[j] = G[j] + off[:, None] * u
    return G, MG
def completed(p, i, G, MG): return torch.cat([p.O[i], G], 1), torch.cat([p.MO[i], MG], 1)
