"""Sketch-RNN completions of every prefix -> runs/srnn_{mode}_{ink,next}.json. mode own: the category's own model (it is TOLD the category); mode all: the 'everything' model, no label"""
import sys, json
from srnn import *
mode, dev, tag = sys.argv[1], sys.argv[2], sys.argv[3]; temp = float(sys.argv[4]) if len(sys.argv) > 4 else .3
have = [c for c in CATS if os.path.exists(f"{HERE}/srnn_models/{c}.gen.json")]
for part in ("ink", "next"):
    A = json.load(open(f"runs/{tag}_{part}.json")); out = {}
    for name in (have if mode == "own" else ["everything"]):
        m = SRNN(name, dev); m.scale *= .35 if mode == "own" else .3; ix = [i for i, p in enumerate(A) if p["c"] == name or mode == "all"]
        for a in range(0, len(ix), 1000):
            b = ix[a:a + 1000]
            for i, r in zip(b, m.complete([(A[i]["s"], A[i]["d"]) for i in b], temp)): out[i] = [np.round(s, 2).tolist() for s in r]
    json.dump(dict(bytes=m.bytes, R=out), open(f"runs/srnn_{mode}_{tag}_{part}_{temp}.json", "w")); print(mode, part, len(out), m.bytes, flush=True)
