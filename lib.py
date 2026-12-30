"""Shared pieces: data loading, arc-length resampling, prefix cutting, GPU rasteriser, chamfer distances, galleries."""
import os, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
CATS = "cat face bicycle rabbit bird fish flower car house snowman".split()
CAT3 = CATS[:3]
P, SMAX = 24, 16                      # points per stroke, strokes per drawing
FRACS = (.25, .5, .75)

def strokes_of(s3):
    """stroke-3 deltas -> list of absolute polylines"""
    xy = np.cumsum(s3[:, :2].astype(np.float64), 0); out, a = [], 0
    for i in np.flatnonzero(s3[:, 2] > 0):
        if i + 1 > a: out.append(xy[a:i + 1])
        a = i + 1
    if a < len(xy): out.append(xy[a:])
    return out

def seglen(s): return np.hypot(*np.diff(s, axis=0).T) if len(s) > 1 else np.zeros(0)
def ink(s): return float(seglen(s).sum())

def resample(s, n=P):
    s = np.asarray(s, float)
    if len(s) == 1: return np.repeat(s, n, 0)
    d = np.concatenate([[0], np.cumsum(seglen(s))])
    if d[-1] == 0: return np.repeat(s[:1], n, 0)
    t = np.linspace(0, d[-1], n)
    return np.stack([np.interp(t, d, s[:, 0]), np.interp(t, d, s[:, 1])], 1)

def cut(strokes, f):
    """first fraction f of the ink. returns (prefix strokes, pen_down?)"""
    total = sum(map(ink, strokes)); left = f * total; out = []
    for s in strokes:
        L = ink(s)
        if L <= left * 1.0001 + 1e-9: out.append(s); left -= L; continue
        if left <= 0.02 * total: return (out, False) if out else ([s[:2]], True)
        d = np.concatenate([[0], np.cumsum(seglen(s))]); k = int(np.searchsorted(d, left)); u = (left - d[k - 1]) / max(d[k] - d[k - 1], 1e-9)
        return out + [np.concatenate([s[:k], [s[k - 1] + u * (s[k] - s[k - 1])]])], True
    return out, False

def load(cat, split, n=None, start=0, smax=SMAX, smin=2):
    d = np.load(f"{HERE}/data/{cat}.npz", encoding="latin1", allow_pickle=True)[split]
    out = []
    for s3 in d[start:]:
        s = strokes_of(s3)
        if smin <= len(s) <= smax and sum(map(ink, s)) > 0: out.append(s)
        if n and len(out) >= n: break
    return out

def pack(sketches, smax=SMAX):
    """list of drawings -> tensor [N,S,P,2], mask [N,S]"""
    X = np.zeros((len(sketches), smax, P, 2), np.float32); M = np.zeros((len(sketches), smax), bool)
    for i, sk in enumerate(sketches):
        for j, s in enumerate(sk[:smax]): X[i, j] = resample(s); M[i, j] = True
    return torch.from_numpy(X), torch.from_numpy(M)

def cached(cat, split, n=None, start=0):
    d = np.load(f"{HERE}/runs/{cat}_{split}.npz"); e = None if n is None else start + n
    return torch.from_numpy(d["X"][start:e]), torch.from_numpy(d["M"][start:e])

def normalise(X, M, size=1.):
    """centre each drawing's bounding box at 0, longest side = size"""
    big = 1e9; m = M[..., None, None]
    lo = torch.where(m, X, X.new_tensor(big)).amin((1, 2)); hi = torch.where(m, X, X.new_tensor(-big)).amax((1, 2))
    c = (lo + hi) / 2; s = (hi - lo).amax(-1).clamp_min(1e-6)
    return (X - c[:, None, None]) / s[:, None, None, None] * size

def raster(X, M, R=48, width=.035, chunk=24):
    """soft anti-aliased picture of each drawing, [N,1,R,R] in 0..1"""
    out = []; g = (torch.arange(R, device=X.device) + .5) / R * 1.16 - .58
    px = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).view(-1, 2)
    for a in range(0, len(X), chunk):
        x = normalise(X[a:a + chunk].float(), M[a:a + chunk]); m = M[a:a + chunk]
        p, q = x[:, :, :-1].flatten(1, 2), x[:, :, 1:].flatten(1, 2); mm = m[..., None].expand(-1, -1, x.shape[2] - 1).flatten(1)
        d = q - p; l2 = (d * d).sum(-1).clamp_min(1e-9)
        # |px - (p + t d)|^2 without storing vectors
        pp = px @ p.transpose(1, 2); pd = px @ d.transpose(1, 2); pd0 = (p * d).sum(-1)[:, None]
        t = ((pd - pd0) / l2[:, None]).clamp(0, 1); n2 = (px * px).sum(-1)[None, :, None]
        r2 = n2 - 2 * pp + (p * p).sum(-1)[:, None] - 2 * t * (pd - pd0) + t * t * l2[:, None]
        r2 = r2.masked_fill(~mm[:, None], 9.).amin(-1).clamp_min(0)
        out.append(torch.exp(-r2 / (width / 2) ** 2 / 2).view(-1, 1, R, R))
    return torch.cat(out)

def chamfer(X, MX, Y, MY):
    """symmetric mean nearest-point distance between two point sets given as strokes (same units)"""
    a = X.flatten(1, 2); b = Y.flatten(1, 2); k = X.shape[2]
    ma = MX[..., None].expand(-1, -1, k).flatten(1); mb = MY[..., None].expand(-1, -1, Y.shape[2]).flatten(1)
    d = torch.cdist(a, b); inf = 1e6
    # weight each point by the ink its stroke carries so dots do not dominate
    wa = torch.linalg.norm(X[:, :, 1:] - X[:, :, :-1], dim=-1).sum(-1)[..., None].expand(-1, -1, k).flatten(1) * ma + 1e-6 * ma
    wb = torch.linalg.norm(Y[:, :, 1:] - Y[:, :, :-1], dim=-1).sum(-1)[..., None].expand(-1, -1, Y.shape[2]).flatten(1) * mb + 1e-6 * mb
    da = d.masked_fill(~mb[:, None], inf).amin(2); db = d.masked_fill(~ma[:, :, None], inf).amin(1)
    return ((da * wa).sum(1) / wa.sum(1).clamp_min(1e-9) + (db * wb).sum(1) / wb.sum(1).clamp_min(1e-9)) / 2

def distances(X, MX, G0, Y, MY, w=(.5, .5)):
    """finished drawing X (strokes from index G0 on are new), human drawing Y. two distances:
    ink: every bit of ink counts the same.  stroke: every stroke counts the same, so a stray or misplaced dot is as wrong as a stray line"""
    n, kx, ky = len(X), X.shape[2], Y.shape[2]; d = torch.cdist(X.flatten(1, 2), Y.flatten(1, 2)); mx = MX[..., None].expand(-1, -1, kx).flatten(1); my = MY[..., None].expand(-1, -1, ky).flatten(1)
    a = d.masked_fill(~my[:, None], 1e6).amin(2).view(n, -1, kx).mean(2) * MX; b = d.masked_fill(~mx[:, :, None], 1e6).amin(1).view(n, -1, ky).mean(2) * MY          # per stroke
    lx = torch.linalg.norm(X[:, :, 1:] - X[:, :, :-1], dim=-1).sum(-1) * MX + 1e-6; ly = torch.linalg.norm(Y[:, :, 1:] - Y[:, :, :-1], dim=-1).sum(-1) * MY + 1e-6
    ink_ = ((a * lx).sum(1) / lx.sum(1) + (b * ly).sum(1) / ly.sum(1)) / 2; new = MX[:, G0:]; return ink_, (a[:, G0:].sum(1) / new.sum(1).clamp_min(1) + b.sum(1) / MY.sum(1).clamp_min(1)) / 2

def gallery(rows, path, cell=110, labels=None, title=None):
    """rows: list of rows; a row is a list of (given strokes, generated strokes). black = human, green = program"""
    from PIL import Image, ImageDraw
    k = 2; W = max(map(len, rows)); left = 150 if labels else 0
    im = Image.new("RGB", ((left + W * cell) * k, len(rows) * cell * k), "white"); dr = ImageDraw.Draw(im)
    for r, row in enumerate(rows):
        if labels: dr.text((8, (r * cell + cell // 2) * k), labels[r], fill="black")
        for c, (a, b) in enumerate(row):
            pts = np.concatenate([np.asarray(s, float).reshape(-1, 2) for s in list(a) + list(b) if len(s)]); lo, hi = pts.min(0), pts.max(0)
            sc = cell * .84 / max((hi - lo).max(), 1e-6); off = np.array([left + c * cell + cell / 2, r * cell + cell / 2]) - (lo + hi) / 2 * sc
            for ss, col in ((a, (20, 20, 20)), (b, (30, 150, 90))):
                for s in ss:
                    if not len(s): continue
                    q = [tuple(v) for v in ((np.asarray(s, float) * sc + off) * k)]
                    if len(q) == 1 or max(np.ptp(np.array(q), 0)) < 3: x, y = q[0]; dr.ellipse((x - 3, y - 3, x + 3, y + 3), fill=col)
                    else: dr.line(q, fill=col, width=3, joint="curve")
    im.save(path)

def raster_fast(X, M, R=32, sig=.75, over=4):
    """splat rasteriser: points along each stroke, weighted by spacing, on a 5x5 patch, clipped at 1. about 50x cheaper than raster()"""
    x = normalise(X.float(), M); b, s = torch.nonzero(M, as_tuple=True); q = x[b, s]; n = q.shape[1]                      # only real strokes
    t = torch.linspace(0, n - 1, (n - 1) * over + 1, device=X.device); i = t.floor().long().clamp(max=n - 2); u = (t - i)[:, None]
    q = (q[:, i] * (1 - u) + q[:, i + 1] * u + .58) / 1.16 * R - .5; step = torch.linalg.norm(q[:, 1:] - q[:, :-1], dim=-1).mean(1, keepdim=True)
    w = (step / (sig * 2.507)).clamp_min(1. / len(t)) .expand(-1, len(t)) * 1.3; q, w = q.reshape(-1, 2), w.reshape(-1); bb = b[:, None].expand(-1, len(t)).reshape(-1)
    c = q.round().long(); o = torch.arange(-2, 3, device=X.device); f = q - c; gx = torch.exp(-(o[None] - f[:, :1]) ** 2 / (2 * sig ** 2)); gy = torch.exp(-(o[None] - f[:, 1:]) ** 2 / (2 * sig ** 2))
    cx = c[:, :1] + o[None]; cy = c[:, 1:] + o[None]; v = w[:, None, None] * gy[:, :, None] * gx[:, None, :]; W = R + 4                          # padded so that border patches stay inside
    ix = (bb[:, None, None] * W + (cy + 2).clamp(0, W - 1)[:, :, None]) * W + (cx + 2).clamp(0, W - 1)[:, None, :]
    im = torch.zeros(len(X) * W * W, device=X.device).index_add_(0, ix.reshape(-1), v.reshape(-1)); return im.view(-1, 1, W, W)[:, :, 2:-2, 2:-2].clamp(max=1)
