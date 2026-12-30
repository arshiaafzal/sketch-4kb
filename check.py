"""Does the JavaScript file decode to the same integers and draw the same strokes as the research code?  python3 check.py figs.pt prog.js"""
import sys, json, subprocess
from build import *; from refine import *
f, prog = sys.argv[1:3]; figs = figs_of(f); dev = "cuda:2"
r = json.loads(subprocess.check_output([f"{HERE}/node/bin/node", "-e", 'const vm=require("vm"),fs=require("fs");vm.runInThisContext(fs.readFileSync(process.argv[1],"utf8"));console.log(JSON.stringify(G.filter(g=>g.length)))', prog])); r = [[t[:2] + t[10:] + t[2:10] for t in g] for g in r]; print("decoded figures identical:", r == figs)
d = torch.load(f); m = Model(d["th"].to(dev), d["MT"].to(dev), 0, d["step"], d["H"]); o = Opt(form="ridge", sig=float(d.get("sig", d["step"])), warp=0, wpow=0); X, M = cached("cat", "valid", 100, 500); b = Bank(CAT3, dev, "valid", 100).batch(torch.arange(300, device=dev), torch.tensor(FRACS, device=dev).repeat(100))
C, pa, ti = fit(m.T(), m.MT, b.O, b.MO, b.D, o); k = C.argmin(1); G_, MG = draw(m.T()[k], m.MT[k], pa[torch.arange(300), k], ti[torch.arange(300), k], b.O, b.MO, b.D, o)
P_ = [dict(s=[b.O[i, j].tolist() for j in range(int(b.MO[i].sum()))], d=1) for i in range(300)]; json.dump(P_, open("/tmp/ck.json", "w")); subprocess.check_call([f"{HERE}/node/bin/node", "run.js", prog, "/tmp/ck.json", "/tmp/ck_out.json"]); R = json.load(open("/tmp/ck_out.json"))["R"]
e = [float(np.abs(np.array(R[str(i)]) - G_[i][MG[i]].cpu().numpy()).max() / float(b.size[i])) if len(R[str(i)]) == int(MG[i].sum()) and len(R[str(i)]) else (0. if len(R[str(i)]) == int(MG[i].sum()) else 9.) for i in range(300)]; print("same strokes in", sum(v < .01 for v in e), "of 300; median difference", np.median(e))
