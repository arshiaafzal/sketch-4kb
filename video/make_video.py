"""Frame-exact clip: every green line is the output of programs/mix3_4096.js, run in the page.
.venv_pw/bin/python video/make_video.py stills t1 t2 ...  |  video"""
import sys, json, base64, os, subprocess, glob, tempfile, re
from concurrent.futures import ProcessPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H); os.environ["PLAYWRIGHT_BROWSERS_PATH"] = f"{R}/.pw"
def page():
    src = open(f"{R}/programs/mix3_4096.js", newline="").read(); b = lambda f: base64.b64encode(open(f, "rb").read()).decode(); js = lambda o: json.dumps(o).replace("</", "<\\/")
    fonts = "".join(f"@font-face{{font-family:'{n}';font-weight:{w};src:url(data:font/woff2;base64,{b(f'{R}/assets/{f}')})}}" for n, w, f in (("Plex", 500, "ibm-plex-mono-latin-500-normal.woff2"), ("Plex", 600, "ibm-plex-mono-latin-600-normal.woff2"), ("LM", 400, "lm-math.woff2")))
    A = json.load(open(f"{R}/runs/test_ink.json")); real = [p["s"] for c in ("cat", "face", "bicycle") for p in [p for p in A if p["c"] == c and p["f"] == .5][:4]]
    t = open(f"{H}/clip2.html").read()
    for k, v in {"/*FONTS*/": fonts, "<script>/*PROGRAM*/</script>": f"<script>(0,eval)({js(src)})</script>", "/*ENGINE*/": open(f"{H}/engine.js").read() + open(f"{H}/fit.js").read(), '/*SRC*/""': js(src), "/*START*/{}": open(f"{H}/starts.json").read(), "/*REAL*/[]": js(real)}.items(): assert k in t, k; t = t.replace(k, v)
    f = tempfile.mktemp(suffix=".html"); open(f, "w").write(t); return f
def work(a):
    f, fr, out = a; from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(viewport=dict(width=1080, height=1080)); err = []; pg.on("pageerror", lambda e: err.append(str(e))); pg.goto("file://" + f); pg.evaluate("Promise.all(['500 20px Plex','600 20px Plex','20px LM'].map(x=>document.fonts.load(x)))"); assert not err, err; n = pg.evaluate("TOTAL")
        for i in fr if fr is not None else []: pg.evaluate(f"show({i})"); pg.screenshot(path=f"{out}/{i:05d}.png")
        if fr is None: print("scene lengths", pg.evaluate("marks"), "figures, winner", pg.evaluate("info"))
        b.close(); assert not err, err; return n
if __name__ == "__main__":
    f = page()
    if sys.argv[1] == "stills": work((f, [round(float(t) * 60) for t in sys.argv[2:]], os.environ["OUT"])); sys.exit()
    import imageio_ffmpeg; N = work((f, None, None)); W = 40; d = tempfile.mkdtemp()
    with ProcessPoolExecutor(W) as ex: list(ex.map(work, [(f, range(k * N // W, (k + 1) * N // W), d) for k in range(W)]))
    assert len(glob.glob(d + "/*.png")) == N
    subprocess.check_call([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", "60", "-i", d + "/%05d.png", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-threads", "8", "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"{H}/sketch_4kb_purple.mp4"]); print(N, "frames", N / 60, "s", os.path.getsize(f"{H}/sketch_4kb_purple.mp4"), "bytes")
