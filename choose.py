"""Choose the figures: greedy + swaps on a table of  misfit[prefix, figure]  and  loss[prefix, figure].
The program will pick the figure with the least misfit, so a set S is worth  mean_j loss[j, argmin_{i in S} misfit[j,i]].
python3 choose.py tag cats candidates_per_cat prefixes_per_cat dev"""
import sys, time
from figs import *
from judge import Judge
def table(T, MT, p, y, J, o, cdw=4., chunk=64, w=None):
    """misfit and loss for every pair. loss = 1 - p(right category | finished picture) + cdw * chamfer/size"""
    C, Ls, F_ = [], [], []; K = len(T)
    for a in range(0, len(p), chunk):
        i = torch.arange(a, min(a + chunk, len(p)), device=T.device); c, pa, ti, ex = fit(T, MT, p.O[i], p.MO[i], p.D[i], o, True); n = len(i)
        ii = i[:, None].expand(-1, K).flatten(); kk = torch.arange(K, device=T.device)[None].expand(n, -1).flatten(); keep = c.flatten() < 1e5; ls = torch.full((n * K,), 2., device=T.device)
        for b in range(0, n * K, 9000):
            u = torch.arange(b, min(b + 9000, n * K), device=T.device); u = u[keep[b:b + 9000]]
            if not len(u): continue
            G, MG = draw(T[kk[u]], MT[kk[u]], pa.flatten(0, 1)[u], ti.flatten()[u], p.O[ii[u]], p.MO[ii[u]], p.D[ii[u]], o); X, M = completed(p, ii[u], G, MG)
            with torch.cuda.amp.autocast(): lp, _ = J(X, M, 4096)
            ls[u] = 1 - lp.float().gather(1, y[ii[u]][:, None])[:, 0].exp() + cdw * sum(distances(X, M, SMAX, p.X[ii[u]], p.M[ii[u]])) / p.size[ii[u]]
        C.append(c); Ls.append(ls.view(n, K)); F_.append(torch.cat([ex, pa[..., :2].abs(), ti[..., None].float()], -1).half())
    return torch.cat(C), torch.cat(Ls), torch.cat(F_)
def prune_dup(T, MT): return T, MT
def greedy(C, L, K, cost=None, start=(), empty=1.5, swaps=2, verbose=False):
    """returns chosen list and the loss after each addition"""
    dev = C.device; N, M = C.shape; best = torch.full((N,), 1e5, device=dev); cur = torch.full((N,), empty, device=dev); S = []; hist = []
    def add(i): nonlocal best, cur; m = C[:, i] < best; best = torch.where(m, C[:, i], best); cur = torch.where(m, L[:, i], cur)
    def rebuild(S): nonlocal best, cur; best = torch.full((N,), 1e5, device=dev); cur = torch.full((N,), empty, device=dev); [add(i) for i in S]
    for i in start: add(i); S.append(i)
    while len(S) < K:
        gain = (cur[:, None] - torch.where(C < best[:, None], L, cur[:, None])).mean(0)
        if cost is not None: gain = gain / cost
        gain[S] = -9; i = int(gain.argmax()); add(i); S.append(i); hist.append(float(cur.mean()))
    for sw in range(swaps):
        for q in range(len(S)):
            R = S[:q] + S[q + 1:]; rebuild(R); t = torch.where(C < best[:, None], L, cur[:, None]).mean(0); t[R] = 9; i = int(t.argmin()); S = R[:q] + [i] + R[q:]; add(i)
    rebuild(S); return S, hist, float(cur.mean())
def data(cats, Kc, Nc, dev, start=(0, 10000), split="train"):
    lib = [cached(c, "train", Kc, start[0]) for c in cats]; T = normalise(torch.cat([a for a, _ in lib]), torch.cat([b for _, b in lib])).to(dev); MT = torch.cat([b for _, b in lib]).to(dev); yT = torch.arange(len(cats)).repeat_interleave(Kc).to(dev)
    va = [cached(c, split, Nc, start[1]) for c in cats]; X = torch.cat([a for a, _ in va]); M = torch.cat([b for _, b in va]); y = torch.cat([torch.full((len(a),), CATS.index(c)) for (a, _), c in zip(va, cats)]).to(dev)
    return T, MT, yT, Prefix(X, M, np.random.default_rng(0).choice(FRACS, len(X)), dev), y
if __name__ == "__main__":
    # python3 choose.py tag cats candidates_per_cat prefixes_per_cat dev part parts : table of quantised candidate figures, split over GPUs
    from codec import *
    tag, cats, Kc, Nc, dev, part, parts = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7]); cats = {"3": CAT3, "10": CATS}.get(cats, cats.split(",")); J = Judge("fast", dev); o = Opt(form="ridge", sig=.08, warp=0, wpow=0); t0 = time.time()
    T, MT, yT, p, y = data(cats, Kc, Nc, dev, start=(0, 12000)); q = quant(analyse(T, 6), .065); T = synth(q * .065); lp, _ = J(T, MT); ty = torch.tensor([CATS.index(c) for c in cats], device=dev)[yT]; good = (lp.gather(1, ty[:, None])[:, 0].exp() > .5) & (MT.sum(1) <= 14); T, MT, yT, q = T[good], MT[good], yT[good], q[good]
    if part == 0: print("candidates", len(T), "prefixes", len(p), flush=True)
    s = slice(part * len(T) // parts, (part + 1) * len(T) // parts); C, L, _ = table(T[s], MT[s], p, y, J, o); torch.save(dict(q=q[s].cpu(), MT=MT[s].cpu(), yT=yT[s].cpu(), C=C.cpu(), L=L.cpu(), fr=p.fr.cpu(), y=y.cpu()), f"runs/tab_{tag}_{part}.pt"); print(part, round(time.time() - t0), "s", flush=True)
