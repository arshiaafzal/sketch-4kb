"""Genetic programming for the choosing rule: which figure best explains the ink?  score(formula) = mean loss of the finished drawings when the figure with the least formula value is used.
python3 evolve_rule.py table K seed dev"""
import sys, random, math, json
from choose import *
tag, K, seed, dev = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; random.seed(seed); torch.manual_seed(0)
d = torch.load(f"runs/table_{tag}.pt"); L, C0 = d["L"].to(dev), d["C"].to(dev); F_ = d["F"].to(dev).float(); n = d["MO"].sum(1).to(dev).float()[:, None]; kT = d["MT"].sum(1).to(dev).float()[None]; D = d["D"].to(dev).float()[:, None]
perm = torch.randperm(len(L), device=dev); h = len(L) // 2; tr, te = perm[:h], perm[h:]
S, _, _ = greedy(C0[tr], L[tr], K, swaps=0); S = torch.tensor(S, device=dev)
T_ = torch.tensor(TS, device=dev)[F_[..., 5].long()]
V = dict(a=F_[..., 0], b=F_[..., 1], z=F_[..., 2].clamp(1e-4, 1e4), e=(F_[..., 3] / F_[..., 4].clamp_min(1e-4)).clamp(.05, 20), n=n.expand_as(L), m=(kT - n).expand_as(L), t=T_ * D + (1 - D), d=D.expand_as(L))
bad = (kT < n)
UN = dict(log=lambda x: x.abs().clamp_min(1e-6).log(), sqrt=lambda x: x.abs().sqrt(), sq=lambda x: x * x)
BI = {"+": torch.add, "-": torch.sub, "*": torch.mul, "/": lambda x, y: x / torch.where(y.abs() < 1e-6, torch.full_like(y, 1e-6), y), "max": torch.maximum}
def rnd(k):
    if k == 0 or random.random() < .25: return random.choice(list(V)) if random.random() < .7 else round(math.exp(random.gauss(-1.5, 1.5)), 3)
    if random.random() < .25: return (random.choice(list(UN)), rnd(k - 1))
    return (random.choice(list(BI)), rnd(k - 1), rnd(k - 1))
def ev(t, W, sh):
    if isinstance(t, str): return W[t]
    if isinstance(t, float) or isinstance(t, int): return torch.full(sh, float(t), device=dev)
    return UN[t[0]](ev(t[1], W, sh)) if len(t) == 2 else BI[t[0]](ev(t[1], W, sh), ev(t[2], W, sh))
def size(t): return 1 if not isinstance(t, tuple) else 1 + sum(map(size, t[1:]))
def text(t): return (t if isinstance(t, str) else f"{t:g}") if not isinstance(t, tuple) else f"{t[0]}({text(t[1])})" if len(t) == 2 else f"max({text(t[1])},{text(t[2])})" if t[0] == "max" else f"({text(t[1])}{t[0]}{text(t[2])})"
def sub_(t, i, new):
    if i == 0: return new
    i -= 1; o = [t[0]]
    for c in t[1:]: s = size(c); o.append(sub_(c, i, new) if 0 <= i < s else c); i -= s
    return tuple(o)
def get(t, i):
    if i == 0: return t
    i -= 1
    for c in t[1:]:
        if i < size(c): return get(c, i)
        i -= size(c)
def mutate(t, pool):
    r = random.random(); i = random.randrange(size(t)); g = get(t, i)
    if r < .35:
        cs = [j for j in range(size(t)) if isinstance(get(t, j), float)]
        if cs: j = random.choice(cs); return sub_(t, j, float(f"{get(t, j) * math.exp(random.gauss(0, .4)):.3g}"))
    if r < .6: return sub_(t, i, rnd(2))
    if r < .8: o = random.choice(pool); return sub_(t, i, get(o, random.randrange(size(o))))
    if r < .9 and isinstance(g, tuple): return sub_(t, i, random.choice(g[1:]))
    return sub_(t, i, (random.choice(list(BI)), g, rnd(1)))
def make(ix, S): W = {k: v[ix][:, S] for k, v in V.items()}; return W, L[ix][:, S], bad[ix][:, S]
def loss(t, W, l, b): v = ev(t, W, l.shape).nan_to_num(1e9, 1e9, 1e9).masked_fill(b, 1e10); return float(l.gather(1, v.argmin(1)[:, None]).mean())
A, B = make(tr, S), make(te, S); base = ("+", "a", ("*", .064, "z")); print("start", text(base), round(loss(base, *A), 4), round(loss(base, *B), 4))
pop = [base] + [mutate(base, [base]) for _ in range(100)] + [rnd(3) for _ in range(150)]; memo = {}
fit_ = lambda t: memo.setdefault(text(t), loss(t, *A)) + .0004 * size(t)
for g in range(45):
    pop = sorted({text(t): t for t in pop if size(t) <= 24}.values(), key=fit_); 
    if g % 15 == 14: print(g, round(fit_(pop[0]), 4), text(pop[0]), flush=True)
    el = pop[:60]; pop = el[:30] + [mutate(random.choice(random.sample(el, 6)[:3]), el) for _ in range(220)]
best = {}
for k in memo: pass
seen = sorted({text(t): t for t in pop}.values(), key=fit_)[:12]; out = []
for t in seen: out.append((round(loss(t, *A), 4), round(loss(t, *B), 4), size(t), text(t)))
for o in out[:5]: print(*o)
json.dump(out, open(f"runs/rule_{tag}_{K}_{seed}.json", "w"))
