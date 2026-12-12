import json, os
d = json.load(open("project/deck.json")); css = open("project/deck.css").read()
head = '<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&family=JetBrains+Mono:wght@400;600&display=swap"><style>*{margin:0;box-sizing:content-box}body{background:#444}section{width:1664px;height:824px;overflow:hidden;margin:0 0 20px 0;position:relative}aside{display:none}x-shape{display:block;clip-path:polygon(0 30%,60% 30%,60% 0,100% 50%,60% 100%,60% 70%,0 70%)}x-icon{display:block;border:4px solid currentColor;border-radius:50%;box-sizing:border-box}table{border-collapse:collapse}th,td{padding:0.35em 0.6em;text-align:left;border-bottom:1px solid #ccc}th{font-weight:600}h1,h2,h3,p{margin:0}a{color:#1F5FA8}' + css + '</style></head><body>'
open("preview6.html", "w").write(head + "\n".join(open(f"project/slides/{i}.html").read() for i in d["order"]) + "</body></html>")
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get('CHROME')); pg = b.new_page(viewport={"width": 1960, "height": 1100}); pg.goto("file://" + os.path.abspath("preview6.html")); pg.wait_for_timeout(2500)
    print(pg.evaluate("""() => [...document.querySelectorAll('section')].map(s => { const r = s.getBoundingClientRect(); let m = 0, w = 0; for (const e of s.querySelectorAll('*')) { const q = e.getBoundingClientRect(); if (q.height) { m = Math.max(m, q.bottom - r.top); w = Math.max(w, q.right - r.left);} } return s.id + ' bottom ' + Math.round(m) + ' right ' + Math.round(w); }).join('\\n')"""))
    os.makedirs("shots", exist_ok=True)
    for k, i in enumerate(d["order"]):
        pg.locator(f"section#{i}").screenshot(path=f"shots/{k:02d}_{i}.png")
    b.close()
