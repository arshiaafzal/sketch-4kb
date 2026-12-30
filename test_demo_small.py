import math, os
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b=p.chromium.launch(); pg=b.new_page(viewport=dict(width=1080,height=800)); err=[]; pg.on("pageerror",lambda e:err.append(str(e))); pg.goto("file://" + os.path.abspath("demo.html")); pg.wait_for_timeout(300)
    pg.click("#sets button[data-k=bicycle]"); pg.click("#sizes button[data-b='128']"); bx=pg.locator("#c").bounding_box(); k=bx["width"]/540
    q=[(bx["x"]+k*(130+65*math.cos(-1.57-6.2*i/40)),bx["y"]+k*(350+65*math.sin(-1.57-6.2*i/40))) for i in range(41)]; pg.mouse.move(*q[0]); pg.mouse.down(); [pg.mouse.move(*v) for v in q]; pg.mouse.up(); pg.wait_for_timeout(400); print(pg.inner_text("#say")); pg.click("#go"); pg.wait_for_timeout(3000); print(pg.inner_text("#say"),err); pg.screenshot(path="/tmp/small.png")
