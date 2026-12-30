"""The final numbers: official test split, 'final' recogniser (never used in any search). python3 report.py -> results.json"""
import sys, json
from evaluate import *
ONLY = sys.argv[1:]; SETS = {"mix3": CAT3, "mix10": CATS, "cat": ["cat"], "face": ["face"], "bicycle": ["bicycle"]}; dev = os.environ.get("DEV", "cuda:3"); out = dict(programs={}, baselines={}, reference={}); procs = int(os.environ.get("PROCS", 60)); saved = {}
def entry(size, r, nx, ms=None): return dict(bytes=size, recognised=[r[f]["rec"] for f in FRACS], chamfer=[r[f]["cd"] for f in FRACS], frechet=r["fd"], next_stroke=nx, by_category=r["rec_by_cat"], ms=ms, se=r["se"])
if ONLY: out = json.load(open("results.json"))  # python3 report.py cat_128 face_128 : rescore just these and merge
for s, cats in SETS.items():
    if ONLY and not any(o.rsplit("_", 1)[0] == s for o in ONLY): continue
    S = Scorer(cats, dev, "test", "final"); lp, _ = S.J(S.Y, S.MY); out["reference"][s] = dict(human_recognised=float((lp.argmax(1) == S.y).float().mean()))
    if s in ("mix3", "mix10") and not ONLY:
        for b in ("nothing", "line", "arc", "mirror"): (a, ms, _), (n, _, _) = run_program(f"baselines/{b}.js", "test", procs); out["baselines"][f"{b}:{s}"] = entry(os.path.getsize(f"baselines/{b}.js"), S.ink(a), S.next(n)); print(line(f"{b} {s}", os.path.getsize(f"baselines/{b}.js"), S.ink(a), S.next(n)), flush=True)
    for m in ([s] if s.startswith("mix") else []) + (["own"] if s != "mix10" else []) + ["all"] if not ONLY else []:
        a, n = [json.load(open(f"runs/srnn_{m}_test_{p}_0.1.json")) for p in ("ink", "next")]; r, nx = S.ink({int(k): v for k, v in a["R"].items()}), S.next({int(k): v for k, v in n["R"].items()}); out["baselines"][f"sketch-rnn {m}:{s}"] = entry(a["bytes"], r, nx); print(line(f"sketch-rnn {m} {s}", a["bytes"], r, nx), flush=True)
    for b in (128, 256, 1024, 4096, 16384):
        f = f"programs/{s}_{b}.js"
        if ONLY and f"{s}_{b}" not in ONLY: continue
        if not os.path.exists(f): print("missing", f); continue
        (a, ms, e1), (n, _, e2) = run_program(f, "test", procs); assert e1 + e2 == 0, (f, e1, e2); size = os.path.getsize(f); assert size <= b, (f, size); r, nx = S.ink(a), S.next(n); out["programs"][f"{s}_{b}"] = entry(size, r, nx, ms); print(line(f"{s} {b}", size, r, nx), f"{ms:.0f} ms", flush=True)
json.dump(out, open("results.json", "w"), indent=1)
