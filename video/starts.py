"""candidate hand-drawn starts for the clip -> contact sheet, finished stroke by stroke exactly like the demo page"""
import sys, json, math, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
def hand(cx, cy, rx, ry, a0, sweep, seed, n=60, wob=.03):
    r = np.random.RandomState(seed); p = r.rand(4) * 6.283; o = []
    for i in range(n + 1):
        t = i / n; a = a0 + sweep * t; k = 1 + wob * (math.sin(2 * a + p[0]) + .6 * math.sin(3 * a + p[1])) + .05 * wob / .03 * (t - .5) * .6; o.append([cx + rx * k * math.cos(a), cy + ry * k * math.sin(a)])
    return o
def line(pts, seed, wob=2.5, n=14):
    r = np.random.RandomState(seed); o = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0); nx, ny = -(y1 - y0) / L, (x1 - x0) / L; b = r.randn() * wob * 1.6
        o += [[x0 + (x1 - x0) * t + nx * b * math.sin(3.14 * t), y0 + (y1 - y0) * t + ny * b * math.sin(3.14 * t)] for t in np.linspace(0, 1, n)[(1 if o else 0):]]
    return o
st = -math.pi / 2; C = {}
for k in range(6):
    C[f"half{k}"] = [hand(540, 520, 250 + 8 * k, 265, st + .05 * k, -(3.0 + .25 * k), k)]
    C[f"ears{k}"] = [hand(540, 580, 235 + 10 * (k % 3), 215, st, -6.15, k), line([(365 - 5 * k, 440), (350, 235 + 8 * k), (475, 375)], k), line([(610, 375), (725, 235 + 8 * k), (715 + 5 * k, 440)], k + 9)]
    C[f"ear{k}"] = C[f"ears{k}"][:2]; C[f"head{k}"] = [hand(540, 540, 240, 255 + 6 * k, st + .1 * k, -6.15, k + 20)]
    C[f"wheels{k}"] = [hand(320, 650, 125, 125, st, -6.2, k + 30), hand(760 - 10 * k, 650, 125, 122, st, -6.2, k + 40)]
    C[f"wheelbar{k}"] = C[f"wheels{k}"][:1] + [line([(320, 650), (440, 440), (650, 440)], k)]
    C[f"onlyears{k}"] = C[f"ears{k}"][1:]
if __name__ == "__main__": json.dump(C, open("video/starts.json", "w"))
