"""Label-free Sketch-RNN trained here on a mix: completions of every prefix.  python3 base_mix.py mix3 cuda:3 valid .1"""
import sys, json
from srnn import *
name, dev, tag, temp = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); d = torch.load(f"runs/srnn_{name}.pt"); s = d["sd"]; u = d["units"]; m = SRNN.__new__(SRNN); m.dev = dev; m.n = u; m.scale = d["scale"]
# torch order: input, forget, cell, output  ->  this file's order: input, cell, forget, output (forget bias is inside the weights, step() adds 1)
ix = torch.cat([torch.arange(0, u), torch.arange(2 * u, 3 * u), torch.arange(u, 2 * u), torch.arange(3 * u, 4 * u)]); m.xh = s["l.weight_ih_l0"][ix].T.to(dev); m.hh = s["l.weight_hh_l0"][ix].T.to(dev); m.b = (s["l.bias_ih_l0"] + s["l.bias_hh_l0"])[ix].to(dev); m.b[2 * u:3 * u] -= 1; m.ow = s["o.weight"].T.to(dev); m.ob = s["o.bias"].to(dev); m.bytes = 2 * sum(v.numel() for v in s.values())
cats = CAT3 if name == "mix3" else CATS
for part in ("ink", "next"):
    A = json.load(open(f"runs/{tag}_{part}.json")); ii = [i for i, p in enumerate(A) if p["c"] in cats]; out = {}
    for a in range(0, len(ii), 500):
        for i, r in zip(ii[a:a + 500], m.complete([(A[i]["s"], A[i]["d"]) for i in ii[a:a + 500]], temp)): out[i] = [np.round(q, 2).tolist() for q in r]
    json.dump(dict(bytes=m.bytes, R=out), open(f"runs/srnn_{name}_{tag}_{part}_{temp}.json", "w"))
