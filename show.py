"""python3 show.py out.png cats n prog.js[=label] ...   validation (or TAG=test) prefixes, first n per category, never hand-picked; three ink shares"""
import sys, json
from evaluate import *
def show(out, cats, n, progs, tag="valid", fr=FRACS):
    A = json.load(open(f"{HERE}/runs/{tag}_ink.json")); rows, lab = [], []; ix = [[i for i, p in enumerate(A) if p["c"] == c and p["f"] == f][:n] for c in cats for f in fr]
    for q in range(len(cats)):
        ii = [i for z in ix[q * len(fr):(q + 1) * len(fr)] for i in z]; rows.append([(A[i]["t"], []) for i in ii]); lab.append("human " + cats[q])
        for p in progs:
            f, _, l = p.partition("="); json.dump([A[i] for i in ii], open("/tmp/sh.json", "w")); subprocess.check_call([NODE, f"{HERE}/run.js", f, "/tmp/sh.json", "/tmp/sho.json"]) if f.endswith(".js") else None
            R = json.load(open("/tmp/sho.json"))["R"] if f.endswith(".js") else {str(k): json.load(open(f))["R"].get(str(i), []) for k, i in enumerate(ii)}; rows.append([(A[i]["s"], R[str(k)]) for k, i in enumerate(ii)]); lab.append(l or f"{os.path.basename(f)} {os.path.getsize(f)}B")
    gallery(rows, out, labels=lab, cell=90)
if __name__ == "__main__": show(sys.argv[1], {"3": CAT3, "10": CATS}.get(sys.argv[2], sys.argv[2].split(",")), int(sys.argv[3]), sys.argv[4:], os.environ.get("TAG", "valid"))
