"""Evolution of the finished integer program. Genome = the figures' integers. A mutation survives if  loss + price*bytes  falls.
python3 evolve.py runs/figs_X.pt out.pt cats kind target_bytes minutes dev"""
import sys, time
from refine import *; import build
def main(inp, out, cats, kind, target, minutes, dev, draw_="smooth", N=6000, pool=None, seed=0):
    torch.manual_seed(seed); cats = {"3": CAT3, "10": CATS}.get(cats, cats.split(",")); d = torch.load(inp); step, H = d["step"], d["H"]; LO, HI = (-5, 5) if kind == "A" else (-16, 15); sig = d.get("sig", step); KAP = round((sig / step) ** 2); o = Opt(form="ridge", sig=sig, warp=0, wpow=0)
    th, MT = d["th"].to(dev).clamp(LO, HI), d["MT"].to(dev); J = [Judge(k, dev) for k in ("fast", "fast3", "fast4")]; bank, bv = Bank(cats, dev, start=20000), Bank(cats, dev, "valid", 2500); JV = [Judge("search", dev)]; t0 = time.time()
    def newbatch():
        i = torch.randint(0, len(bank.X), (N,), device=dev); return bank.batch(i, torch.tensor(FRACS, device=dev)[torch.arange(N, device=dev) % 3], torch.rand(N, device=dev) < .25)
    T_ = lambda th: synth(th.float() * step)
    def bfit(T, M): r = [fit(T, M, b.O[a], b.MO[a], b.D[a], o) for a in torch.arange(N, device=dev).split(max(1, 400000 // len(T)))]; return [torch.cat(z) for z in zip(*r)]
    @torch.no_grad()
    def loss_of(j, T, M, pa, ti):
        """loss of prefix j[i] finished with figure i"""
        r = []
        for a in torch.arange(len(j), device=dev).split(2500):
            class Bb: pass
            c = Bb(); q = j[a]; c.O, c.MO, c.D, c.X, c.M, c.y, c.size = b.O[q], b.MO[q], b.D[q], b.X[q], b.M[q], b.y[q], b.size[q]
            G, MG = draw(T[a], M[a], pa[a], ti[a], c.O, c.MO, c.D, o); X = torch.cat([c.O, G], 1); Mm = torch.cat([c.MO, MG], 1); p = pic("fast", X, Mm); r.append(sum(1 - torch.softmax(z.n(p), 1).gather(1, c.y[:, None])[:, 0] for z in J) / 3 + 4 * (lambda z: z[0] + STR * z[1])(distances(X, Mm, SMAX, c.X, c.M)) / c.size)
        return torch.cat(r) if r else torch.zeros(0, device=dev)
    def figs(th, MT): return [[th[k, s].reshape(-1).long().tolist() for s in range(MT.shape[1]) if MT[k, s]] for k in range(len(th))]
    def size(th, MT): src, _ = build.program(figs(th, MT), kind, draw_, KAP); return len(src.encode())
    def cost_model(th, MT):
        """price of every stroke in characters under the current code"""
        if kind == "A": nz = (th.abs().sum(-1) > 0); last = (nz * torch.arange(1, H + 1, device=dev)).amax(-1).clamp_min(1); return (last + 1) * MT
        tab = torch.zeros(H, 2, 32, device=dev); q = (th[MT] + 16).long()
        for h in range(H):
            for a in range(2): tab[h, a] = torch.bincount(q[:, h, a], minlength=32) + .4
        tab = -(tab / tab.sum(-1, keepdim=True)).log2(); v = (th + 16).long(); return sum(tab[h, a][v[..., h, a]] for h in range(H) for a in range(2)) * MT / 7 + .1 * MT
    @torch.no_grad()
    def mutate(th, MT, r):
        """one random change per figure"""
        K = len(th); th, MT = th.clone(), MT.clone(); n = MT.sum(1); ar = torch.arange(K, device=dev); s = (torch.rand(K, device=dev) * n).long(); kind_ = torch.multinomial(torch.tensor([.34, .2, .12, .1, .09, .15], device=dev), K, replacement=True)
        a = kind_ == 0; nm = 1 + (torch.rand(K, device=dev) < .3).long(); hh = torch.randint(0, H, (K,), device=dev); ax = torch.randint(0, 2, (K,), device=dev); dl = torch.randint(0, 2, (K,), device=dev) * 2. - 1; th[ar[a], s[a], hh[a], ax[a]] += dl[a]                       # nudge one constant
        a = kind_ == 1; hz = torch.randint(1, H, (K,), device=dev); th[ar[a], s[a], hz[a]] = 0                                                                                    # erase one harmonic
        a = (kind_ == 2) & (n > 2)                                                                                                                                             # drop a stroke
        for k in torch.nonzero(a)[:, 0].tolist(): q = torch.cat([torch.arange(int(s[k])), torch.arange(int(s[k]) + 1, SMAX), s[k:k + 1].cpu()]); th[k] = th[k, q]; MT[k] = MT[k, q]; MT[k, -1] = False
        a = (kind_ == 3) & (n > 1); s2 = (s + 1).clamp(max=SMAX - 1); sw = a & (s2 < n); x = th[ar[sw], s[sw]].clone(); th[ar[sw], s[sw]] = th[ar[sw], s2[sw]]; th[ar[sw], s2[sw]] = x                 # swap drawing order
        a = kind_ == 4; th[ar[a], s[a], 0] += torch.randint(-1, 2, (int(a.sum()), 2), device=dev)                                                                                  # move a stroke
        a = kind_ == 5; th[ar[a], s[a]] += (torch.randn(int(a.sum()), H, 2, device=dev) * .6).round()                                                                                # shake a stroke
        return th.clamp(LO, HI), MT
    b = newbatch(); bytes_ = size(th, MT); price = 1.5e-5 if kind == "B" else 6e-5; M = 6 if len(th) < 200 else 2; r = 0; acc = 0; print("start", bytes_, "bytes", len(th), "figures", validate(Model(th, MT, 0, step, H), o, bv, JV, 6000), flush=True)
    while time.time() - t0 < minutes * 60:
        if r % 4 == 0: b = newbatch()
        T = T_(th); C, pa, ti = bfit(T, MT); (c2, k2) = C.topk(min(2, len(th)), 1, largest=False); k = k2[:, 0]; j = torch.arange(N, device=dev); base = loss_of(j, T[k], MT[k], pa[j, k], ti[j, k])
        # price of bytes follows the budget
        cur = size(th, MT); over = cur - target; price = min(max(price * (1.25 if over > 0 else .85), 5e-6), 1e-3)
        cm = cost_model(th, MT).sum(1)
        # death: figures that earn less than they cost
        if over > 0 and len(th) > 2 and r % 2 == 1:
            alt = loss_of(j, T[k2[:, 1]], MT[k2[:, 1]], pa[j, k2[:, 1]], ti[j, k2[:, 1]]); gain = torch.zeros(len(th), device=dev).index_add_(0, k, (alt - base).nan_to_num(5.)) / N; bad = torch.nonzero(gain < price * cm)[:, 0]; bad = bad[(gain - price * cm)[bad].argsort()][:max(1, len(th) // 25)]
            if len(bad): kp = torch.ones(len(th), dtype=torch.bool, device=dev); kp[bad] = False; th, MT = th[kp], MT[kp]; r += 1; continue
        mt = [mutate(th, MT, r) for _ in range(M)]; mth, mMT = torch.cat([a for a, _ in mt]), torch.cat([a for _, a in mt]); own = torch.arange(len(th), device=dev).repeat(M); mT = T_(mth); mC, mpa, mti = bfit(mT, mMT); dcm = cost_model(mth, mMT).sum(1) - cm[own]
        without = torch.where(k[:, None] == own[None], c2[:, 1:2] if len(th) > 1 else torch.full((N, 1), 1e5, device=dev), c2[:, :1]); win = mC < without                      # does the mutant win this prefix?
        wasown = k[:, None] == own[None]; pj, pm = torch.nonzero(win, as_tuple=True); lw = loss_of(pj, mT[pm], mMT[pm], mpa[pj, pm], mti[pj, pm]); dw = (lw - base[pj]).nan_to_num(9.); dl = torch.zeros(len(mth), device=dev).index_add_(0, pm, dw); var = torch.zeros(len(mth), device=dev).index_add_(0, pm, dw ** 2)
        lj, lm = torch.nonzero(wasown & ~win, as_tuple=True)                                                                                                                  # prefixes it used to win go to the runner-up
        if len(lj): uj, inv = lj.unique(return_inverse=True); q = k2[uj, 1]; alt = loss_of(uj, T[q], MT[q], pa[uj, q], ti[uj, q]); da = (alt[inv] - base[lj]).nan_to_num(9.); dl.index_add_(0, lm, da); var.index_add_(0, lm, da ** 2)
        score = (dl + 1.5 * var.sqrt()) / N + price * dcm      # improvement must beat 1.5 standard errors; sc = score.view(M, -1); bs, bi = sc.min(0); ok = bs < -2e-6; pickm = bi * len(th) + torch.arange(len(th), device=dev); th = torch.where(ok[:, None, None, None], mth[pickm], th); MT = torch.where(ok[:, None], mMT[pickm], MT); acc += int(ok.sum()); r += 1
        if r % max(1, int(os.environ.get("EVERY", 60))) == 0: print(r, "loss", round(float(base.nan_to_num(9.).mean()), 4), "bytes", cur, "figures", len(th), "accepted", acc, "price", f"{price:.1e}", validate(Model(th, MT, 0, step, H), o, bv, JV, 6000), round(time.time() - t0), "s", flush=True)
    # finish inside the budget
    while size(th, MT) > target:
        T = T_(th); C, pa, ti = bfit(T, MT); k2 = C.topk(2, 1, largest=False)[1]; j = torch.arange(N, device=dev); l = [loss_of(j, T[k2[:, z]], MT[k2[:, z]], pa[j, k2[:, z]], ti[j, k2[:, z]]) for z in (0, 1)]; gain = torch.zeros(len(th), device=dev).index_add_(0, k2[:, 0], (l[1] - l[0]).nan_to_num(5.)) / N / cost_model(th, MT).sum(1); kp = torch.ones(len(th), dtype=torch.bool, device=dev); kp[gain.argmin()] = False; th, MT = th[kp], MT[kp]
    torch.save(dict(th=th.cpu(), MT=MT.cpu(), bias=torch.zeros(len(th)), step=step, sig=sig, H=H), out); print("end", size(th, MT), "bytes", len(th), "figures", validate(Model(th, MT, 0, step, H), o, bv, JV, 6000), flush=True)
if __name__ == "__main__": a = sys.argv; main(a[1], a[2], a[3], a[4], int(a[5]), float(a[6]), a[7], *(a[8:9]))
