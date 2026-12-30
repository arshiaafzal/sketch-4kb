"""Symbolic program search for the smallest budgets. A genome is a JavaScript program: a frame measured from the ink + formulas for x and y of point t on new stroke i.
python3 gp.py cats budget seed minutes dev"""
import sys, random, math, json, time
from refine import *
FRAMES = dict(   # name: (javascript that measures the frame, origin x, origin y, unit)
 half=("[x,y]=s[0];b=s[s.length>>1][1]-y;", "x", "y", "b"),                                               # first stroke: where it starts, and how far down it is half way
 half2=("[x,y]=s[0];[a,b]=s[s.length>>1];x+=a;y+=b;x/=2;b-=y/=2;", "x", "y", "b"),                         # middle between start and half-way point of the first stroke
 mean=("E=S.flat();n=E.length;x=y=b=0;E.map(p=>{x+=p[0]/n;y+=p[1]/n});E.map(p=>b+=Math.abs(p[0]-x)/n);", "x", "y", "b"),      # centre of all ink, mean sideways distance
 box=("[x,y,a,b]=[0,1].flatMap(k=>[Math.min(...S.flat().map(p=>p[k]))]).concat([0,1].map(k=>Math.max(...S.flat().map(p=>p[k]))));x+=a;x/=2;b-=y;", "x", "y", "b"))  # bounding box: top middle, height
UN, BI = ("sin", "cos"), ("+", "-", "*", "/", ">", "%")
CONST = [1, 2, 3, 4, 5, 6, 7, 8, 9, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.2, 1.5, 1.8, 2.5]
def rnd_(k, r):
    if k == 0 or r.random() < .3: return r.choice(["t", "i", "t", "i", "e"]) if r.random() < .55 else r.choice(CONST)
    return (r.choice(UN), rnd_(k - 1, r)) if r.random() < .25 else (r.choice(BI[:4] if r.random() < .85 else BI), rnd_(k - 1, r), rnd_(k - 1, r))
PREC = {">": 1, "+": 2, "-": 2, "*": 3, "/": 3, "%": 3}
def num(c): s = f"{c:g}"; return s[1:] if s.startswith("0.") else s
def js(g, p=0):
    if isinstance(g, str): return g
    if not isinstance(g, tuple): return num(g) if g >= 0 else (f"({g:g})" if p else f"{g:g}")
    if len(g) == 2: return f"{g[0]}({js(g[1])})"
    q = PREC[g[0]]; s = js(g[1], q) + g[0] + js(g[2], q + (g[0] in "-/%>*" and g[0] != "*")); return f"({s})" if q < p else s
def val(g, V):
    if isinstance(g, str): return V[g]
    if not isinstance(g, tuple): return torch.full_like(V["t"], float(g))
    if len(g) == 2: return getattr(torch, g[0])(val(g[1], V))
    a, b = val(g[1], V), val(g[2], V); return a + b if g[0] == "+" else a - b if g[0] == "-" else a * b if g[0] == "*" else a / b if g[0] == "/" else (a > b).float() if g[0] == ">" else torch.fmod(a, b)
def depthsize(g): return 1 + sum(map(depthsize, g[1:])) if isinstance(g, tuple) else 1
def get(t, i):
    if i == 0: return t
    i -= 1
    for c in t[1:]:
        if i < depthsize(c): return get(c, i)
        i -= depthsize(c)
def put(t, i, new):
    if i == 0: return new
    i -= 1; o = [t[0]]
    for c in t[1:]: s = depthsize(c); o.append(put(c, i, new) if 0 <= i < s else c); i -= s
    return tuple(o)
class G_:  # frame, number of strokes, points, start (0: always all strokes; 1: skip as many as the human has drawn), fx, fy
    def __init__(s, fr, n, m, st, fx, fy): s.fr, s.n, s.m, s.st, s.fx, s.fy = fr, n, m, st, fx, fy
    def code(s):
        pre, ox, oy, u = FRAMES[s.fr]; fx, fy = js(s.fx, 3), js(s.fy, 3); body = fx + fy; trig = "sin" in body or "cos" in body; use_e = any(v == "e" for v in leaves(s.fx) + leaves(s.fy)); arg = "S" if (use_e or s.st or s.fr in ("mean", "box")) else "([s])"
        if arg == "S" and s.fr in ("half", "half2"): pre = "[s]=S;" + pre
        if use_e: pre += "e=S.length;"
        pt = f"[{','.join(map(str, range(s.m)))}].map(t=>[{ox}+{u}*{fx},{oy}+{u}*{fy}])"
        if s.st: loop = f"for(Z=[],i=S.length;i<{s.n + 1};i++)Z.push({pt});return Z"
        else: loop = f"return[{','.join(map(str, range(1, s.n + 1)))}].map(i=>{pt})"
        return f"F={arg}=>{{{pre}{'with(Math)' if trig and not s.st else ''}{loop}}}" if not (trig and s.st) else f"F={arg}=>{{with(Math){{{pre.replace('Math.', '')}{loop}}}}}"
    def size(s): return len(s.code())
def leaves(g): return [g] if not isinstance(g, tuple) else sum(map(leaves, g[1:]), [])
class World:
    def __init__(s, cats, dev, N, seed, split="train"):
        s.dev = dev; bank = Bank(cats, dev, split, 20000 if split == "train" else 2500); g = torch.Generator(device=dev); g.manual_seed(seed); s.N = N; i = torch.randint(0, len(bank.X), (N,), generator=g, device=dev); s.b = b = bank.batch(i, torch.tensor(FRACS, device=dev)[torch.arange(N, device=dev) % 3]); w = b.MO.sum(1)
        s.e = w.float(); s.p0 = b.O[:, 0, 0]; h = b.O[:, 0, Q // 2]; m = b.MO[..., None]; al = b.O; n = (w * Q).float(); mx = (al[..., 0] * m).sum((1, 2)) / n; my = (al[..., 1] * m).sum((1, 2)) / n; big = 1e9; mm = b.MO[..., None, None]; lo = torch.where(mm, al, al.new_tensor(big)).amin((1, 2)); hi = torch.where(mm, al, al.new_tensor(-big)).amax((1, 2))
        s.F = dict(half=(s.p0[:, 0], s.p0[:, 1], h[:, 1] - s.p0[:, 1]), half2=((s.p0[:, 0] + h[:, 0]) / 2, (s.p0[:, 1] + h[:, 1]) / 2, (h[:, 1] - s.p0[:, 1]) / 2), mean=(mx, my, ((al[..., 0] - mx[:, None, None]).abs() * m).sum((1, 2)) / n), box=((lo[:, 0] + hi[:, 0]) / 2, lo[:, 1], hi[:, 1] - lo[:, 1]))
    def draw(s, g):
        N = s.N; S = 7; ox, oy, u = s.F[g.fr]; t = torch.linspace(0, g.m - 1, Q, device=s.dev)[None, None].expand(N, S, Q); i = torch.arange(1, S + 1, device=s.dev).float()[None, :, None].expand(N, S, Q); e = s.e[:, None, None].expand(N, S, Q); V = dict(t=t, i=i, e=e)
        # the program joins m sampled points with straight lines: sample there, then interpolate
        ti = torch.arange(g.m, device=s.dev).float(); W = dict(t=ti[None, None].expand(N, S, g.m), i=i[..., :1].expand(N, S, g.m), e=e[..., :1].expand(N, S, g.m)); x = ox[:, None, None] + u[:, None, None] * val(g.fx, W); y = oy[:, None, None] + u[:, None, None] * val(g.fy, W); z = torch.stack([x, y], -1); fin = torch.isfinite(z).all(-1).all(-1); z = z.nan_to_num(0, 1e5, -1e5).clamp(-1e5, 1e5)      # javascript: 0/0, 3%0 and 1/0 make a stroke disappear
        k = t[0, 0].floor().long().clamp(max=g.m - 2); f = (t[0, 0] - k)[:, None]; z = z[:, :, k] * (1 - f) + z[:, :, k + 1] * f; idx = i[..., 0]; M = (idx <= g.n) & ((idx >= s.e[:, None]) if g.st else (idx > 0)) & fin; return z, M
    @torch.no_grad()
    def loss(s, gs, J, full=False):
        out = []
        c_ = max(1, 4600 // s.N)
        for a in range(0, len(gs), c_):
            D = [s.draw(g) for g in gs[a:a + c_]]; k = len(D); X = torch.cat([torch.cat([s.b.O, z], 1) for z, _ in D]); M = torch.cat([torch.cat([s.b.MO, m], 1) for _, m in D]); y = s.b.y.repeat(k); p = pic("fast", X, M); pr = sum(1 - torch.softmax(j.n(p), 1).gather(1, y[:, None])[:, 0] for j in J) / len(J)
            cd = sum(distances(X, M, SMAX, sub(s.b.X).repeat(k, 1, 1, 1), s.b.M.repeat(k, 1))) / s.b.size.repeat(k); out.append((pr + 4 * cd.clamp(max=2)).view(k, -1).mean(1)); 
        return torch.cat(out).tolist()
def mutate(g, pool, r):
    h = G_(g.fr, g.n, g.m, g.st, g.fx, g.fy); q = r.random()
    if q < .08: h.n = max(1, min(7, h.n + r.choice([-1, 1]))); return h
    if q < .13: h.m = max(2, min(12, h.m + r.choice([-2, -1, 1, 2]))); return h
    if q < .16: h.st = 1 - h.st; return h
    if q < .19: h.fr = r.choice(list(FRAMES)); return h
    if q < .24: o = r.choice(pool); h.fx, h.fy = (o.fx, h.fy) if r.random() < .5 else (h.fx, o.fy); return h
    w = "fx" if r.random() < .5 else "fy"; t = getattr(h, w); i = r.randrange(depthsize(t)); c = get(t, i); q = r.random()
    if q < .35:
        cs = [j for j in range(depthsize(t)) if isinstance(get(t, j), (int, float))]
        if cs: j = r.choice(cs); v = get(t, j); k = min(range(len(CONST)), key=lambda z: abs(CONST[z] - v)); new = r.choice(CONST) if r.random() < .3 else round(max(.01, v * math.exp(r.gauss(0, .3))), 1 if r.random() < .6 else 2) or .1; t = put(t, j, new)
        else: t = put(t, i, rnd_(1, r))
    elif q < .6: t = put(t, i, rnd_(2, r))
    elif q < .75: t = put(t, i, (r.choice(BI), c, rnd_(1, r)) if r.random() < .5 else (r.choice(BI), rnd_(1, r), c))
    elif q < .85 and isinstance(c, tuple): t = put(t, i, r.choice(c[1:]))
    else: o = r.choice(pool); d = getattr(o, r.choice(["fx", "fy"])); t = put(t, i, get(d, r.randrange(depthsize(d))))
    setattr(h, w, t); return h
if __name__ == "__main__":
    cats, budget, seed, minutes, dev = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]; cs = {"3": CAT3, "10": CATS}.get(cats, cats.split(",")); r = random.Random(seed); torch.manual_seed(seed); J = [Judge(k, dev) for k in ("fast", "fast3", "fast4")]; t0 = time.time()
    small, big = World(cs, dev, 384, seed + 1), World(cs, dev, 3000, 77); isl = 4; pops = []
    circ = [G_("half2", 3, 10, 0, ("sin", "t"), ("cos", "t")), G_("half", 4, 9, 1, ("-", ("/", "i", 4), .5), ("sin", "i")), G_("mean", 3, 9, 0, ("+", "i", ("sin", "t")), ("cos", "t"))]
    for _ in range(isl): pops.append([mutate(mutate(r.choice(circ), circ, r), circ, r) for _ in range(120)] + [G_(r.choice(list(FRAMES)), r.randint(1, 6), r.randint(4, 11), r.randint(0, 1), rnd_(3, r), rnd_(3, r)) for _ in range(150)])
    memo = {}; hall = {}; g_ = 0
    while time.time() - t0 < minutes * 60:
        g_ += 1
        if g_ % 12 == 0: small = World(cs, dev, 384 if g_ < 100 else 768, seed + g_); memo = {}
        for q in range(isl):
            pop = [g for g in {g.code(): g for g in pops[q]}.values() if g.size() <= budget]; new = [g for g in pop if g.code() not in memo]
            for g, l in zip(new, small.loss(new, J) if new else []): memo[g.code()] = l if l == l else 99
            pop.sort(key=lambda g: memo[g.code()] + 1e-5 * g.size()); el = pop[:25]; pops[q] = el + [mutate(r.choice(r.sample(el, min(6, len(el)))[:2]), el, r) if r.random() < .75 else mutate(mutate(r.choice(el), el, r), el, r) for _ in range(75)]
            if g_ % 10 == 0:
                top = [g for g in el[:3] if g.code() not in hall]
                for g, l in zip(top, big.loss(top, J) if top else []): hall[g.code()] = (l, g)
            if g_ % 25 == 0 and q: pops[q] += pops[q - 1][:3]
        if g_ % 60 == 0: b = min(hall.values(), key=lambda z: z[0]); print(g_, round(b[0], 4), b[1].size(), b[1].code(), round(time.time() - t0), "s", flush=True)
    best = sorted(hall.values(), key=lambda z: z[0])[:10]; v = World(cs, dev, 6000, 5, "valid").loss([g for _, g in best], J); i = int(np.argmin(v)); print("best on validation", round(v[i], 4), best[i][1].size(), best[i][1].code()); json.dump([(round(a, 4), g.code()) for a, (_, g) in zip(v, best)], open(f"runs/gp_{cats}_{budget}_{seed}.json", "w"), indent=0)
