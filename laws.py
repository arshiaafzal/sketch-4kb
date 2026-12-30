"""Measure regularities of human sketching. python3 laws.py -> runs/laws.json"""
import json, math
from lib import *
dev = "cuda:2"; res = {}
def dct(X, K=12):
    t = (torch.arange(P, device=X.device) + .5) / P; k = torch.arange(K, device=X.device)
    B = torch.cos(math.pi * k[:, None] * t[None]) * (2 / P); B[0] /= 2; return torch.einsum("kp,...pd->...kd", B, X)
for c in CATS:
    X, M = [v.to(dev) for v in cached(c, "train", 20000)]; X = normalise(X, M); C = dct(X); E = (C ** 2).sum(-1)[M]   # [strokes,K]
    L = torch.linalg.norm(X[:, :, 1:] - X[:, :, :-1], dim=-1).sum(-1)
    e = E[:, 1:]; big = L[M] > .15; m = e[big].mean(0); lk = torch.arange(1, 12, device=dev).float().log(); s = -(((lk[1:] - lk[1:].mean()) * (m[1:].log() - m[1:].log().mean())).sum() / ((lk[1:] - lk[1:].mean()) ** 2).sum())
    r = dict(energy_share_by_harmonics={k: round(float(m[:k].sum() / m.sum()), 4) for k in (1, 2, 3, 4, 6)}, spectral_exponent=round(float(s), 2))
    # copy law: explain stroke j by an earlier stroke i under {copy, mirror x, mirror y, rotate 180} x {same, reversed direction} + shift + one scale. error relative to own size
    A = X - X.mean(2, keepdim=True); n = torch.sqrt((A ** 2).sum((2, 3)).clamp_min(1e-9)); U = A / n[..., None, None]
    best = torch.full((len(X), SMAX), 9., device=dev); kind = torch.zeros(len(X), SMAX, dtype=torch.long, device=dev); chance = best.clone(); perm = torch.randperm(len(X), device=dev)
    for q, (sx, sy, rev) in enumerate([(a, b, d) for a, b in ((1, 1), (-1, 1), (1, -1), (-1, -1)) for d in (0, 1)]):
        V = U * torch.tensor([sx, sy], device=dev).float(); V = V.flip(2) if rev else V
        for (S, MS, tgt) in ((V, M, 0), (V[perm], M[perm], 1)):
            cc = torch.einsum("nipd,njpd->nij", S, U); ratio = (n if tgt == 0 else n[perm])[:, :, None] / n[:, None]; err = (2 - 2 * cc).clamp_min(0).sqrt()
            err = err.masked_fill(~MS[:, :, None] | (ratio > 1.8) | (ratio < .55), 9.); i, j = torch.meshgrid(torch.arange(SMAX), torch.arange(SMAX), indexing="ij"); err[:, i >= j] = 9.
            v = err.amin(1)
            if tgt == 0: kind = torch.where(v < best, torch.full_like(kind, q // 2), kind); best = torch.minimum(best, v)
            else: chance = torch.minimum(chance, v)
    m2 = M.clone(); m2[:, 0] = False; m2 &= L > .05
    ok = best[m2] < .35; r["later strokes that repeat an earlier one"] = round(float(ok.float().mean()), 3); r["same, against another person's drawing"] = round(float((chance[m2] < .35).float().mean()), 3)
    r["kind of repeat (copy, mirror-x, mirror-y, turn)"] = [round(float((kind[m2][ok] == k).float().mean()), 2) for k in range(4)]
    # mirror symmetry of the whole drawing about the bbox centre of the first big stroke or of the whole
    pic = raster(X[:4000], M[:4000], 40, .06); r["mirror correlation left-right, up-down"] = [round(float(torch.nn.functional.cosine_similarity((pic - pic.mean((1,2,3), keepdim=True)).flatten(1), (pic - pic.mean((1,2,3), keepdim=True)).flip(d).flatten(1)).mean()), 3) for d in (3, 2)]
    gap = torch.linalg.norm(X[:, :, 0] - X[:, :, -1], dim=-1) / L.clamp_min(1e-6); r["long strokes that close on themselves"] = round(float((gap[M & (L > .8)] < .12).float().mean()), 3); r["first stroke ink share"] = round(float((L[:, 0] / (L * M).sum(1)).mean()), 3)
    res[c] = r; print(c, json.dumps(r), flush=True)
json.dump(res, open("runs/laws.json", "w"), indent=1)
