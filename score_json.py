"""python3 score_json.py cats tag prefix_of_files(temp included) : scores saved Sketch-RNN outputs"""
import sys
from evaluate import *
cats = {"3": CAT3, "10": CATS}.get(sys.argv[1], sys.argv[1].split(",")); tag = sys.argv[2]; S = Scorer(cats, tag=tag, judge="final" if tag == "test" else "search")
for f in sys.argv[3:]:
    n, t = f.split(":"); a, b = [json.load(open(f"runs/srnn_{n}_{tag}_{p}_{t}.json")) for p in ("ink", "next")]; print(line(f"sketch-rnn {n} T={t}", a["bytes"], S.ink({int(k): v for k, v in a["R"].items()}), S.next({int(k): v for k, v in b["R"].items()})), flush=True)
