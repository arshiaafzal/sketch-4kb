"""Size against quality, from results.json -> pareto.png   (.venv_pw/bin/python chart.py)"""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.lines import Line2D
R = json.load(open("results.json")); INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"; COL = {"25%": "#257de0", "50%": "#f47230", "75%": "#00b894"}; SIZES = (128, 256, 1024, 4096, 16384)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "xtick.color": SOFT, "ytick.color": SOFT})
fig, ax = plt.subplots(2, 2, figsize=(12, 8.8), dpi=150)
for col, (s, name) in enumerate((("mix3", "Cat, face or bicycle, no label given"), ("mix10", "Ten categories, no label given"))):
    pts = [(i + 1, R["programs"][f"{s}_{b}"]) for i, b in enumerate(SIZES) if f"{s}_{b}" in R["programs"]]; nn = R["baselines"][f"sketch-rnn {s}:{s}"]; geo = [R["baselines"][f"{g}:{s}"] for g in ("line", "arc", "mirror")]
    for row, key in enumerate(("recognised", "chamfer")):
        a = ax[row][col]; a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); [a.spines[k].set_visible(False) for k in ("top", "right", "left")]; a.spines["bottom"].set_color(GRID); a.tick_params(length=0); a.tick_params(axis="x", pad=9)
        for i, c in enumerate(COL.values()):
            a.plot([x for x, _ in pts], [r[key][i] for _, r in pts], color=c, lw=2, marker="o", ms=9, mec="white", mew=2, zorder=3); a.plot([6.2], [nn[key][i]], marker="D", ms=9, mfc="white", mec=c, mew=2, zorder=3); a.plot([-.2], [(max if row == 0 else min)(v[key][i] for v in geo)], marker="s", ms=8, mfc="white", mec=c, mew=2, zorder=3)
            v = pts[-1][1][key][i]; a.annotate(f"{v:.0%}" if row == 0 else f"{v:.3f}", (pts[-1][0], v), xytext=(9, -4), textcoords="offset points", color=INK, fontsize=9); v = nn[key][i]; a.annotate(f"{v:.0%}" if row == 0 else f"{v:.3f}", (6.2, v), xytext=(10, -4), textcoords="offset points", color=INK, fontsize=9)
        a.set_xlim(-.7, 7); a.set_xticks([-.2, 1, 2, 3, 4, 5, 6.2]); a.set_xticklabels(["best simple\ngeometry", "128 B", "256 B", "1 KB", "4 KB", "16 KB", f"Sketch-RNN\n{nn['bytes'] / 1e6:.1f} MB"]); a.set_ylim(0, 1 if row == 0 else .15)
        if row == 0: a.set_title(name, loc="left", color=INK, fontsize=12, fontweight="bold", pad=24); a.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        a.text(0, 1.03, "Finished drawings recognised (higher is better)" if row == 0 else "Distance to the human's own drawing, share of its size (lower is better)", transform=a.transAxes, color=SOFT, fontsize=9.5)
fig.legend([Line2D([], [], color=c, lw=2, marker="o", ms=9, mec="white", mew=2) for c in COL.values()], [f"{f} of the ink given" for f in COL], loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(.035, .955), labelcolor=INK)
fig.suptitle("Kilobyte programs against a megabyte network", x=.045, y=.985, ha="left", fontsize=15, fontweight="bold", color=INK); fig.tight_layout(rect=(.02, 0, 1, .935), h_pad=2.5); fig.savefig("pareto.png")
