"""Best program per set for 128 and 256 bytes, by validation loss; the losing family stays listed in the output"""
import json, glob, os
N = {"3": "mix3", "10": "mix10"}
for s in ("3", "10", "cat", "face", "bicycle"):
    for b in (128, 256):
        c = [(v, k.split("/")[-1].split("_")[0], t) for k in glob.glob(f"runs/gp_{s}_{b}_*.json") + glob.glob(f"runs/poly_{s}_{b}_*.json") for v, t in json.load(open(k)) if len(t.encode()) <= b]
        if not c: print("none", s, b); continue
        v, fam, t = min(c); open(f"programs/{N.get(s, s)}_{b}.js", "w", newline="").write(t); print(N.get(s, s), b, len(t.encode()), "bytes", fam, "loss", v, {f: min(z[0] for z in c if z[1] == f) for f in {z[1] for z in c}}, repr(t) if b == 128 else "")
