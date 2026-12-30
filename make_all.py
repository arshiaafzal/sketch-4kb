"""Job queue: refine -> evolve -> build for every set and budget, and the symbolic search for the two smallest budgets.  python3 make_all.py figs|gp gpu,gpu,..."""
import sys, os, subprocess, threading, queue, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
SETS = ["3", "10", "cat", "face", "bicycle"]; NAME = {"3": "mix3", "10": "mix10"}
def sh(c, log): return subprocess.run(c, shell=True, stdout=open(f"runs/log/{log}.log", "w"), stderr=subprocess.STDOUT).returncode
def figs(s, b, dev):
    n = NAME.get(s, s); tab = "p10" if s == "10" else "p3"; tag = f"{n}_{b}"
    per = {"mix3": 32.5, "mix10": 23.5, "cat": 37., "face": 31., "bicycle": 33.}[n]                     # characters per figure, measured in a first pass
    if b == 1024: K, env, kind, draw, steps, lam, mins = 15, "NXW=2 KIND=A KAP=1 SIG=.09 H=5 ANC=.1", "A", "plain", 900, "1e-2", 3
    else: K, env, kind, draw, steps, lam, mins = int((b - 955) / per * 1.05), "NXW=2 KIND=B KAP=3 ANC=.1", "B", "smooth", 1000 if b == 4096 else 1200, "3e-2", .3
    if os.path.exists(f"programs/{tag}.js"): return tag, "already there"
    r = sh(f"{env} SUF=_{tag} python3 refine.py {n} {s} {K} {steps} {dev} {lam} {tab}", f"refine_{tag}") or sh(f"EVERY=20 python3 evolve.py runs/figs_{n}_{K}_{tag}.pt runs/evo_{tag}.pt {s} {kind} {b} {mins} {dev} {draw}", f"evolve_{tag}")
    r = r or sh(f"python3 build.py runs/evo_{tag}.pt programs/{tag}.js {kind} {draw}", f"build_{tag}"); return tag, r
def gp(s, b, seed, dev, prog="gp"): return f"{prog} {s} {b} {seed}", sh(f"python3 {prog}.py {s} {b} {seed} 4 {dev}", f"{prog}_{NAME.get(s, s)}_{b}_{seed}")
def poly(s, b, seed, dev): return gp(s, b, seed, dev, "polyfig")
jobs = queue.Queue()
if sys.argv[1] == "figs": [jobs.put((figs, (s, b))) for b in (4096, 16384, 1024) for s in SETS]
else: [jobs.put((f, (s, b, seed))) for seed in (0, 1) for f, b in ((gp, 128),) + (((gp, 256),) if seed == 0 else ()) for s in SETS]
def work(dev):
    while True:
        try: f, a = jobs.get_nowait()
        except queue.Empty: return
        t = time.time(); print(*f(*a, dev), round(time.time() - t), "s", flush=True)
th = [threading.Thread(target=work, args=(f"cuda:{g}",)) for g in sys.argv[2].split(",")]; [t.start() for t in th]; [t.join() for t in th]; print("all done", flush=True)
