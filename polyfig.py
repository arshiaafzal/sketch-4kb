"""256 bytes: one figure, written as text, one character per point on an 11 x 11 grid, placed in a frame measured from the ink. Evolved from human drawings.
python3 polyfig.py cats budget seed minutes dev"""
import sys, random, json, time
from gp import *
class Fig:
    def __init__(s, fr, sk, ox, oy, k, S): s.fr, s.sk, s.ox, s.oy, s.k, s.S = fr, sk, ox, oy, k, S          # frame, skip strokes already drawn?, grid origin, grid units per frame unit, strokes [[(gx,gy),...],...]
    def code(s):
        pre, X, Y, u = FRAMES[s.fr]; one = not s.sk and s.fr in ("half", "half2"); t = "~".join("".join(chr(1 + x + 11 * y) for x, y in q) for q in s.S); t = t.replace("\\", "\\\\").replace("`", "\\`").replace("\r", "\\r").replace("${", "\\${")
        if not one and s.fr in ("half", "half2"): pre = "[s]=S;" + pre
        return f"F={'([s])' if one else 'S'}=>{{{pre}{u}/={num(s.k)};return`{t}`.split`~`{'.slice(S.length-1)' if s.sk else ''}.map(q=>[...q].map(c=>(c=c.charCodeAt()-1,[{X}+{u}*(c%11-{s.ox}),{Y}+{u}*((c/11|0)-{s.oy})])))}}"
    def size(s): return len(s.code())
    def copy(s): return Fig(s.fr, s.sk, s.ox, s.oy, s.k, [list(q) for q in s.S])
def draw(w, g):
    n = min(len(g.S), 14); ox, oy, u = w.F[g.fr]; Z = torch.zeros(14, Q, 2); 
    for i, q in enumerate(g.S[:14]): Z[i] = torch.from_numpy(resample(np.array(q, float) - [g.ox, g.oy], Q))
    Z = Z.to(w.dev) / g.k; z = torch.stack([ox[:, None, None] + u[:, None, None] * Z[None, ..., 0], oy[:, None, None] + u[:, None, None] * Z[None, ..., 1]], -1); idx = torch.arange(14, device=w.dev)[None]; M = (idx < n).expand(w.N, -1); return z, (M & (idx >= w.e[:, None] - 1)) if g.sk else M
World.draw = lambda w, g: draw(w, g)
def human(bank, i, r):
    """a real drawing in the frame its own first stroke defines, on the grid"""
    M = bank.M[i]; X = bank.X[i][M].cpu().numpy(); fr = r.choice(["half2", "half2", "mean", "box"]); s = X[0]; 
    if fr == "half2": o = (s[0] + s[P // 2]) / 2; u = (s[P // 2] - s[0])[1] / 2
    elif fr == "mean": o = X.reshape(-1, 2)[:P].mean(0); u = np.abs(s[:, 0] - o[0]).mean()
    else: o = np.array([(s[:, 0].min() + s[:, 0].max()) / 2, s[:, 1].min()]); u = np.ptp(s[:, 1])
    if abs(u) < .05 * np.ptp(X.reshape(-1, 2), 0).max(): return None
    Y = (X - o) / u; R = Y[1:].reshape(-1, 2); lo, hi = R.min(0), R.max(0); k = float(f"{10 / max((hi - lo).max(), .1):.1g}"); ox, oy = [int(np.clip(round(-l * k), 0, 10)) for l in lo]; st = []
    for q in Y[1:]:
        m = 2 if np.hypot(*np.diff(q, axis=0).T).sum() * k < 1.3 else r.choice([2, 3, 4, 5]); z = np.clip(np.round(resample(q, m) * k + [ox, oy]), 0, 10).astype(int); z = [tuple(int(v) for v in p) for p in z]; st.append([p for j, p in enumerate(z) if j == 0 or p != z[j - 1]] if len(set(z)) > 1 else [z[0], z[0]])
    return Fig(fr, r.random() < .5, ox, oy, k, st)
def mutate_(g, pool, r):
    h = g.copy(); q = r.random(); c = lambda v: max(0, min(10, v)); i = r.randrange(len(h.S)); s = h.S[i]
    if q < .4: j = r.randrange(len(s)); s[j] = (c(s[j][0] + r.choice([-1, 0, 1])), c(s[j][1] + r.choice([-1, 0, 1])))
    elif q < .5: a, b = r.choice([-1, 0, 1]), r.choice([-1, 0, 1]); h.S[i] = [(c(x + a), c(y + b)) for x, y in s]
    elif q < .58 and len(s) > 2: s.pop(r.randrange(len(s)))
    elif q < .64: j = r.randrange(len(s)); s.insert(j, (c(s[j][0] + r.choice([-1, 0, 1])), c(s[j][1] + r.choice([-1, 0, 1]))))
    elif q < .74 and len(h.S) > 1: h.S.pop(i)
    elif q < .82: o = r.choice(pool); h.S.insert(r.randrange(len(h.S) + 1), list(r.choice(o.S)))
    elif q < .86: h.S.append([(10 - x, y) for x, y in s])                      # mirror a stroke
    elif q < .9 and len(h.S) > 1: j = r.randrange(len(h.S)); h.S[i], h.S[j] = h.S[j], h.S[i]
    elif q < .92: h.sk = not h.sk
    elif q < .96: h.k = float(f"{h.k * r.choice([.8, .9, 1.1, 1.25]):.2g}")
    else: h.ox, h.oy = max(0, h.ox + r.choice([-1, 0, 1])), max(0, h.oy + r.choice([-1, 0, 1]))
    return h
if __name__ == "__main__":
    cats, budget, seed, minutes, dev = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]; cs = {"3": CAT3, "10": CATS}.get(cats, cats.split(",")); r = random.Random(seed); torch.manual_seed(seed); J = [Judge(k, dev) for k in ("fast", "fast3", "fast4")]; t0 = time.time()
    small, big = World(cs, dev, 384, seed + 1), World(cs, dev, 3000, 77); bank = Bank(cs, dev, n=3000, start=30000); start = []
    while len(start) < 500:
        g = human(bank, r.randrange(len(bank.X)), r)
        while g and g.size() > budget and len(g.S) > 1: g.S.pop(r.randrange(len(g.S)))
        if g and g.size() <= budget and g.S: start.append(g)
    l = small.loss(start, J); start = [start[i] for i in np.argsort(l)[:90]]; pops = [start[i::3] for i in range(3)]; memo, hall, n = {}, {}, 0
    while time.time() - t0 < minutes * 60:
        n += 1
        if n % 12 == 0: small = World(cs, dev, 384 if time.time() - t0 < minutes * 30 else 900, seed + n); memo = {}
        for q in range(3):
            pop = [g for g in {g.code(): g for g in pops[q]}.values() if g.size() <= budget and g.S]; new = [g for g in pop if g.code() not in memo]
            for g, v in zip(new, small.loss(new, J) if new else []): memo[g.code()] = v if v == v else 99
            pop.sort(key=lambda g: memo[g.code()]); el = pop[:15]; ch = []
            for _ in range(60):
                g = mutate_(r.choice(r.sample(el, min(5, len(el)))[:2]), start, r)
                if r.random() < .3: g = mutate_(g, start, r)
                ch.append(g)
            pops[q] = el + ch
            if n % 10 == 0:
                for g, v in zip(el[:2], big.loss(el[:2], J)): hall[g.code()] = (v, g)
            if n % 40 == 0 and q: pops[q] += pops[q - 1][:2]
    best = sorted(hall.values(), key=lambda z: z[0])[:10]; v = World(cs, dev, 6000, 5, "valid").loss([g for _, g in best], J); i = int(np.argmin(v)); print(n, "generations; start", round(min(l), 4), "best on validation", round(v[i], 4), best[i][1].size(), repr(best[i][1].code())); json.dump(sorted((round(a, 4), g.code()) for a, (_, g) in zip(v, best)), open(f"runs/poly_{cats}_{budget}_{seed}.json", "w"), indent=0)
