"""Fill the tables of README.md from results.json"""
import json, os
R = json.load(open("results.json")); P, B = R["programs"], R["baselines"]; pc = lambda r: " / ".join(f"{100 * v:.0f}" for v in r["recognised"]) + "%"; d = lambda r: " / ".join(f"{v:.3f}" for v in r["chamfer"])
def row(n, r): return f"| {n} | {r['bytes']:,} | {pc(r)} | {d(r)} | {r['next_stroke']:.2f} |"
def table(s, base): return "\n".join(["| Program | Bytes | Recognised, 25 / 50 / 75% | Distance | Next stroke |", "|---|---|---|---|---|"] + [row(n, B[f"{k}:{s}"]) for n, k in base] + [row(f"`{s}_{b}.js`", P[f"{s}_{b}"]) for b in (128, 256, 1024, 4096, 16384)])
geo = [("Draw nothing", "nothing"), ("Continue straight", "line"), ("Continue the arc", "arc"), ("Mirror the ink", "mirror")]
one = "\n".join(["| Program | Bytes | Recognised, 25 / 50 / 75% | Distance | Next stroke |", "|---|---|---|---|---|"] + [x for c in ("cat", "face", "bicycle") for x in [row(f"Sketch-RNN, Google's {c} model", B[f"sketch-rnn own:{c}"])] + [row(f"`{c}_{b}.js`", P[f"{c}_{b}"]) for b in (128, 256, 1024, 4096)]])
t = open("readme_template.md").read()
for k, v in {"MIX3": table("mix3", geo + [("Sketch-RNN, trained here", "sketch-rnn mix3"), ("Google's three models, told the category", "sketch-rnn own"), ("Google's \"everything\" model", "sketch-rnn all")]), "MIX10": table("mix10", geo + [("Sketch-RNN, trained here", "sketch-rnn mix10")]), "ONE": one, "HUMAN": f"{100 * R['reference']['mix3']['human_recognised']:.0f}%", "BIKE": open("programs/bicycle_128.js").read()}.items(): t = t.replace(f"@{k}@", v)
open("README.md", "w").write(t)
