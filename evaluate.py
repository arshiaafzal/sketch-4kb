"""Held-out evaluation on the official Sketch-RNN test split.
make -> writes the prefix sets.   score(name, outputs) -> one result line.   python3 evaluate.py prog1.js prog2.js ... scores program files."""
import json, sys, subprocess, tempfile, time
from lib import *
N = 250                                    # test drawings per category
NODE = f"{HERE}/node/bin/node"
def make(split="test", n=N, tag="test"):
    ink_, bound = [], []
    for c in CATS:
        sk = load(c, split, n)
        for i, s in enumerate(sk):
            for f in FRACS:
                p, d = cut(s, f); ink_.append(dict(c=c, i=i, f=f, d=int(d), s=[np.round(a, 2).tolist() for a in p], t=[a.tolist() for a in s]))
                k = min(max(int(round(f * len(s))), 1), len(s) - 1); bound.append(dict(c=c, i=i, f=f, d=0, s=[a.tolist() for a in s[:k]], t=[a.tolist() for a in s], k=k))
    json.dump(ink_, open(f"{HERE}/runs/{tag}_ink.json", "w")); json.dump(bound, open(f"{HERE}/runs/{tag}_next.json", "w")); print(len(ink_), len(bound))
def frechet(a, b):
    a, b = a.double(), b.double(); ma, mb = a.mean(0), b.mean(0); ca, cb = [(z - z.mean(0)).T @ (z - z.mean(0)) / (len(z) - 1) for z in (a, b)]
    l, v = torch.linalg.eigh(ca); r = v @ torch.diag(l.clamp_min(0).sqrt()) @ v.T; return float(((ma - mb) ** 2).sum() + ca.trace() + cb.trace() - 2 * torch.linalg.eigvalsh(r @ cb @ r).clamp_min(0).sqrt().sum())
_c = {}
class Scorer:
    def __init__(s, cats, dev="cuda:2", tag="test", judge="final"):
        from judge import Judge, JUNK
        s.dev, s.cats, s.tag = dev, cats, tag; s.J = Judge(judge, dev); s.A = json.load(open(f"{HERE}/runs/{tag}_ink.json")); s.B = json.load(open(f"{HERE}/runs/{tag}_next.json"))
        s.idx = [i for i, p in enumerate(s.A) if p["c"] in cats]; s.y = torch.tensor([CATS.index(s.A[i]["c"]) for i in s.idx], device=dev); s.fr = np.array([s.A[i]["f"] for i in s.idx])
        s.Y, s.MY = s.t([s.A[i]["t"] for i in s.idx]); s.size = s.sz(s.Y, s.MY); _, s.fe = s.J(s.Y, s.MY)
    def t(s, l, smax=40): X, M = pack(l, smax); return X.to(s.dev), M.to(s.dev)
    def sz(s, X, M): m = M[..., None, None]; return (torch.where(m, X, X.new_tensor(-1e9)).amax((1, 2)) - torch.where(m, X, X.new_tensor(1e9)).amin((1, 2))).amax(-1)
    def ink(s, out):
        """out: dict index -> new strokes. recognised rate, chamfer to the human's own finished drawing, Frechet distance of features to human drawings"""
        X, M = s.t([[*s.A[i]["s"], *[a for a in out.get(i, []) if len(a)]] for i in s.idx]); lp, fe = s.J(X, M); ok = (lp.argmax(1) == s.y).float().cpu().numpy(); cd = torch.cat([chamfer(X[a:a+100], M[a:a+100], s.Y[a:a+100], s.MY[a:a+100]) for a in range(0, len(X), 100)]).div(s.size).cpu().numpy()
        r = {}
        for f in FRACS: q = s.fr == f; r[f] = dict(rec=float(ok[q].mean()), cd=float(cd[q].mean()), fd=float(np.mean([frechet(fe[(s.y.cpu().numpy() == CATS.index(c)) & q], s.fe[(s.y.cpu().numpy() == CATS.index(c)) & q]) for c in s.cats])))
        r["rec"], r["cd"], r["fd"] = [float(np.mean([r[f][k] for f in FRACS])) for k in ("rec", "cd", "fd")]; r["rec_by_cat"] = {c: round(float(ok[(s.y == CATS.index(c)).cpu().numpy()].mean()), 3) for c in s.cats}; r["se"] = float(ok.std() / len(ok) ** .5); return r
    def next(s, out):
        """distance between the first new stroke and the human's next stroke, share of the drawing's size; no stroke = a dot where the pen was"""
        ix = [i for i, p in enumerate(s.B) if p["c"] in s.cats]; pr, tr = [], []
        for i in ix: p = s.B[i]; o = [a for a in out.get(i, []) if len(a)]; pr.append([o[0] if o else p["s"][-1][-1:]]); tr.append([p["t"][p["k"]]])
        a, b = s.t(pr, 1), s.t(tr, 1); return float((chamfer(*a, *b) / s.size).mean())
def run_program(path, tag="test", procs=24):
    r = []
    for part in ("ink", "next"):
        d = tempfile.mkdtemp(); ps = [subprocess.Popen(["nice", NODE, f"{HERE}/run.js", path, f"{HERE}/runs/{tag}_{part}.json", f"{d}/{k}", str(k), str(procs)]) for k in range(procs)]; [p.wait() for p in ps]
        o = [json.load(open(f"{d}/{k}")) for k in range(procs)]; r.append(({int(i): v for q in o for i, v in q["R"].items()}, float(np.mean([q["ms"] for q in o])), sum(q["bad"] for q in o)))
    return r
def line(name, size, r, nx): return f"{name:28s} {size:>9} B | recognised " + " ".join(f"{r[f]['rec']:.3f}" for f in FRACS) + f" | chamfer " + " ".join(f"{r[f]['cd']:.4f}" for f in FRACS) + f" | FD {r['fd']:.1f} | next {nx:.4f} | " + " ".join(f"{c}:{v:.2f}" for c, v in r["rec_by_cat"].items())
if __name__ == "__main__":
    if sys.argv[1] == "make": make(); make("valid", 120, "valid"); sys.exit()
    tag = os.environ.get("TAG", "valid"); procs = int(os.environ.get("PROCS", 40)); cats = {"3": CAT3, "10": CATS}.get(sys.argv[1], sys.argv[1].split(",")); S = Scorer(cats, tag=tag, judge=os.environ.get('JUDGE', 'final' if tag == 'test' else 'search'))
    for f in sys.argv[2:]: (a, ms, bad), (b, _, bad2) = run_program(f, tag, procs); print(line(os.path.basename(f), os.path.getsize(f), S.ink(a), S.next(b)), f"| {ms:.1f} ms", f"| {bad + bad2} errors" if bad + bad2 else "", flush=True)
