"""Put the finished program files, byte for byte, into one self-contained page: demo.html (works by double-click, no server)."""
import json, os, sys, base64
HERE = os.path.dirname(os.path.abspath(__file__)); src = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/programs"; out = {}
try: score = json.load(open(f"{HERE}/results.json"))["programs"]
except Exception: score = {}
for s in ("mix3", "mix10", "cat", "face", "bicycle"):
    for b in (128, 256, 1024, 4096, 16384):
        p = f"{src}/{s}_{b}.js"
        if os.path.exists(p):
            t = open(p, newline="").read(); r = score.get(f"{s}_{b}"); out.setdefault(s, {})[str(b)] = dict(src=t, score=r and r["recognised"])
font = lambda n, w, f: f"@font-face{{font-family:'{n}';font-weight:{w};src:url(data:font/woff2;base64,{base64.b64encode(open(f'{HERE}/assets/{f}', 'rb').read()).decode()})}}"
fonts = "".join(font("Plex", w, f"ibm-plex-mono-latin-{w}-normal.woff2") for w in (500, 600)) + font("LM", 400, "lm-math.woff2")
t = open(f"{HERE}/demo_template.html").read().replace("/*PROGRAMS*/{}", json.dumps(out).replace("</", "<\\/")).replace("/*FONTS*/", fonts); [open(f"{HERE}/{n}.html", "w").write(t) for n in ("demo", "index")]; print({k: list(v) for k, v in out.items()}, len(t), "bytes of page")
