"""Drive the page like a person: draw with the mouse, look at the live guess, finish the drawing. writes screenshots"""
import math, os, sys, json
from playwright.sync_api import sync_playwright
def circle(cx, cy, r, a0, a1, n=40, ry=None): return [(cx + r * math.cos(a0 + (a1 - a0) * i / n), cy + (ry or r) * math.sin(a0 + (a1 - a0) * i / n)) for i in range(n + 1)]
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport=dict(width=1080, height=800)); err = []; pg.on("pageerror", lambda e: err.append(str(e))); pg.on("console", lambda m: err.append(m.text) if m.type == "error" else None)
    pg.goto("file://" + os.path.abspath("demo.html")); pg.wait_for_timeout(300); bx = pg.locator("#c").bounding_box(); k = bx["width"] / 540
    def draw(pts, up=True):
        q = [(bx["x"] + x * k, bx["y"] + y * k) for x, y in pts]; pg.mouse.move(*q[0]); pg.mouse.down(); [pg.mouse.move(*v) for v in q[1:]]
        if up: pg.mouse.up()
    st = -math.pi / 2; tests = dict(head_half=[circle(270, 270, 130, st, st - 3.6)], head=[circle(270, 280, 130, st, st - 6.2)], wheel=[circle(130, 380, 65, st, st - 6.2)], ears=[circle(270, 300, 120, st, st - 6.2), [(180, 220), (170, 110), (240, 185)]])
    for name, strokes in tests.items():
        pg.click("#clear"); [draw(s, up=not (name == "head_half")) for s in strokes]; pg.wait_for_timeout(500); pg.screenshot(path=f"/tmp/d_{name}_1.png"); pg.mouse.up(); pg.wait_for_timeout(200); pg.click("#go"); pg.wait_for_timeout(6000); pg.screenshot(path=f"/tmp/d_{name}_2.png"); print(name, pg.inner_text("#say"), pg.inner_text("#size"))
    for s in pg.locator("#sets button").all():
        s.click()
        for i in range(pg.locator("#sizes button").count()): pg.locator("#sizes button").nth(i).click(); pg.wait_for_timeout(700); print(pg.locator("#sets button[aria-pressed=true]").inner_text(), pg.inner_text("#size"), pg.inner_text("#say"))
    print("page errors:", err); b.close()
