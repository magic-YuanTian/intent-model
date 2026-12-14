"""Editable .pptx from the rendered HTML slides: boxes become shapes, text becomes text boxes, tables become tables.
Positions and sizes come from the browser layout (1920x1080 canvas, padding included)."""
import json, os, re, html
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

W, H = 12192000, 6858000
PX = W / 1920                                   # EMU per CSS pixel
d = json.load(open("project/deck.json")); css = open("project/deck.css").read()
head = ('<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;600&family=JetBrains+Mono:wght@400;600&display=swap">'
        '<style>*{margin:0;box-sizing:border-box}body{background:#888}section{width:1920px;height:1080px;overflow:hidden;position:relative}aside{display:none}'
        'x-shape{display:block}x-icon{display:none}table{border-collapse:collapse}th,td{padding:0.35em 0.6em;text-align:left;border-bottom:1px solid #ccc}th{font-weight:600}h1,h2,h3,p{margin:0}' + css + '</style></head><body>')
open("editable.html", "w").write(head + "\n".join(open(f"project/slides/{i}.html").read() for i in d["order"]) + "</body></html>")

JS = r"""
(sec) => {
  const R = sec.getBoundingClientRect(), out = [];
  const box = e => { const b = e.getBoundingClientRect(); return [b.left - R.left, b.top - R.top, b.width, b.height]; };
  const col = c => { const m = c && c.match(/rgba?\(([^)]+)\)/); if (!m) return null; const v = m[1].split(',').map(s => parseFloat(s)); if (v.length > 3 && v[3] === 0) return null; return v.slice(0, 3); };
  for (const e of sec.querySelectorAll('*')) {
    if (e.closest('aside')) continue;
    const s = getComputedStyle(e); if (s.display === 'none' || s.visibility === 'hidden') continue;
    const [x, y, w, h] = box(e); if (w < 2 || h < 2) continue;
    const tag = e.tagName.toLowerCase();
    if (tag === 'table') {
      const cellRuns = c => { const rr = []; const w = (n, b, co, f) => { for (const k of n.childNodes) { if (k.nodeType === 3) { if (k.textContent) rr.push({t: k.textContent.replace(/\s+/g, ' '), b, col: co, f}); } else if (k.tagName === 'BR') rr.push({t: '\n', b, col: co, f}); else if (k.nodeType === 1) { const cs = getComputedStyle(k); w(k, parseInt(cs.fontWeight) >= 600, col(cs.color), cs.fontFamily.split(',')[0].replace(/['"]/g, '')); } } }; const cs = getComputedStyle(c); w(c, parseInt(cs.fontWeight) >= 600, col(cs.color), cs.fontFamily.split(',')[0].replace(/['"]/g, '')); return rr; };
      const rows = [...e.rows].map(r => [...r.cells].map(c => ({t: c.innerText.trim(), runs: cellRuns(c), b: parseInt(getComputedStyle(c).fontWeight) >= 600,
        col: col(getComputedStyle(c).color), bg: col(getComputedStyle(c.parentElement).backgroundColor), fs: parseFloat(getComputedStyle(c).fontSize),
        al: getComputedStyle(c).textAlign, w: c.getBoundingClientRect().width, h: c.getBoundingClientRect().height, span: c.colSpan, rspan: c.rowSpan})));
      out.push({k: 'table', x, y, w, h, rows}); continue;
    }
    if (e.closest('table')) continue;
    if (tag === 'ul' || tag === 'ol') { const ls = getComputedStyle(e.querySelector('li') || e);
      out.push({k: 'list', x, y, w, h, items: [...e.querySelectorAll(':scope > li')].map(li => li.innerText.trim()), fs: parseFloat(ls.fontSize), col: col(ls.color),
        gap: parseFloat(s.rowGap) || 0}); continue; }
    if (e.closest('ul, ol')) continue;
    if (tag === 'x-shape') { out.push({k: 'arrow', x, y, w, h, fill: col(s.backgroundColor)}); continue; }
    const bg = col(s.backgroundColor), bw = parseFloat(s.borderTopWidth) || 0, bc = col(s.borderTopColor);
    if (bg || (bw > 0 && bc)) out.push({k: 'rect', x, y, w, h, fill: bg, line: bw > 0 ? bc : null, lw: bw, r: parseFloat(s.borderTopLeftRadius) || 0});
    const textChild = [...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
    if (['p', 'h1', 'h2', 'h3', 'li'].includes(tag) || (textChild && !['span', 'b', 'i', 'a', 'br'].includes(tag))) {
      const runs = [];
      const walk = (n, bold, color) => {
        for (const c of n.childNodes) {
          if (c.nodeType === 3) { if (c.textContent) runs.push({t: c.textContent.replace(/\s+/g, ' '), b: bold, col: color, f: getComputedStyle(c.parentElement).fontFamily.split(',')[0].replace(/['"]/g, '')}); }
          else if (c.tagName === 'BR') runs.push({t: '\n', b: bold, col: color});
          else if (c.nodeType === 1 && !['P','H1','H2','H3','DIV'].includes(c.tagName)) { const cs = getComputedStyle(c); walk(c, parseInt(cs.fontWeight) >= 600, col(cs.color)); }
        }
      };
      walk(e, parseInt(s.fontWeight) >= 600, col(s.color));
      if (runs.some(r => r.t.trim())) out.push({k: 'text', x, y, w, h, runs, fs: parseFloat(s.fontSize), font: s.fontFamily.split(',')[0].replace(/['"]/g, ''),
        al: s.textAlign, pl: parseFloat(s.paddingLeft) || 0, pt: parseFloat(s.paddingTop) || 0});
    }
  }
  const sb = col(getComputedStyle(sec).backgroundColor);
  return {bg: sb, items: out};
}"""

rgb = lambda c: RGBColor(*[int(v) for v in c])
prs = Presentation(); prs.slide_width, prs.slide_height = Emu(W), Emu(H)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ["CHROME"]); pg = b.new_page(viewport={"width": 1940, "height": 1100})
    pg.goto("file://" + os.path.abspath("editable.html")); pg.wait_for_timeout(2500)
    for sid in d["order"]:
        data = pg.locator(f"section#{sid}").evaluate(JS)
        sl = prs.slides.add_slide(prs.slide_layouts[6])
        if data["bg"]:
            sl.background.fill.solid(); sl.background.fill.fore_color.rgb = rgb(data["bg"])
        for it in data["items"]:
            x, y, w, h = (Emu(int(v * PX)) for v in (it["x"], it["y"], it["w"], it["h"]))
            if it["k"] == "rect":
                shp = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if it["r"] > 4 else MSO_SHAPE.RECTANGLE, x, y, w, h)
                if it["r"] > 4: shp.adjustments[0] = min(0.5, it["r"] / max(min(it["w"], it["h"]), 1))
                if it["fill"]: shp.fill.solid(); shp.fill.fore_color.rgb = rgb(it["fill"])
                else: shp.fill.background()
                if it["line"]: shp.line.color.rgb = rgb(it["line"]); shp.line.width = Emu(int(it["lw"] * PX))
                else: shp.line.fill.background()
                shp.shadow.inherit = False
            elif it["k"] == "arrow":
                shp = sl.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, x, y, w, h)
                shp.fill.solid(); shp.fill.fore_color.rgb = rgb(it["fill"] or (120, 120, 120)); shp.line.fill.background(); shp.shadow.inherit = False
            elif it["k"] == "text":
                tb = sl.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
                tf.margin_left = Emu(int(it["pl"] * PX)); tf.margin_right = Emu(0); tf.margin_top = Emu(int(it["pt"] * PX)); tf.margin_bottom = Emu(0)
                para = tf.paragraphs[0]
                para.alignment = {"center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}.get(it["al"], PP_ALIGN.LEFT)
                for r in it["runs"]:
                    parts = r["t"].split("\n")
                    for j, part in enumerate(parts):
                        if j: para = tf.add_paragraph(); para.alignment = tf.paragraphs[0].alignment
                        if not part: continue
                        run = para.add_run(); run.text = part
                        run.font.size = Pt(it["fs"] * 0.5); run.font.bold = r["b"]; run.font.name = {"Space Grotesk": "Arial", "Inter": "Arial", "JetBrains Mono": "Consolas"}.get(r.get("f") or it["font"], "Arial")
                        if r["col"]: run.font.color.rgb = rgb(r["col"])
            elif it["k"] == "list":
                from pptx.oxml.ns import qn
                tb = sl.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
                for j, t in enumerate(it["items"]):
                    pa = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
                    run = pa.add_run(); run.text = t; run.font.size = Pt(it["fs"] * 0.5); run.font.name = "Arial"
                    if it["col"]: run.font.color.rgb = rgb(it["col"])
                    pPr = pa._p.get_or_add_pPr(); pPr.set("marL", str(int(36 * PX))); pPr.set("indent", str(int(-30 * PX)))
                    sp = pPr.makeelement(qn("a:spcBef"), {}); pts = sp.makeelement(qn("a:spcPts"), {"val": str(int(it["gap"] * 0.5 * 100)) if j else "0"}); sp.append(pts); pPr.append(sp)
                    bc = pPr.makeelement(qn("a:buClr"), {}); c = bc.makeelement(qn("a:srgbClr"), {"val": "B4560F"}); bc.append(c); pPr.append(bc)
                    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
            elif it["k"] == "table":
                rows = it["rows"]; ncol = max(sum(c["span"] for c in r) for r in rows)
                gt = sl.shapes.add_table(len(rows), ncol, x, y, w, h).table
                widths = [c["w"] for c in max(rows, key=len)]
                if len(widths) == ncol:
                    for j, cw in enumerate(widths): gt.columns[j].width = Emu(int(cw * PX))
                occupied = set()
                for i, r in enumerate(rows):
                    gt.rows[i].height = Emu(int(r[0]["h"] * PX)) if r else gt.rows[i].height
                    j = 0
                    for c in r:
                        while (i, j) in occupied: j += 1
                        cell = gt.cell(i, j)
                        if c["span"] > 1 or c["rspan"] > 1:
                            cell.merge(gt.cell(i + c["rspan"] - 1, j + c["span"] - 1))
                            for a in range(i, i + c["rspan"]):
                                for bb in range(j, j + c["span"]): occupied.add((a, bb))
                        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                        cell.margin_left = cell.margin_right = Emu(int(10 * PX)); cell.margin_top = cell.margin_bottom = Emu(int(4 * PX))
                        if c["bg"]: cell.fill.solid(); cell.fill.fore_color.rgb = rgb(c["bg"])
                        else: cell.fill.solid(); cell.fill.fore_color.rgb = RGBColor(255, 255, 255)
                        tf = cell.text_frame; tf.text = ""; pa = tf.paragraphs[0]
                        al = {"center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}.get(c["al"], PP_ALIGN.LEFT); pa.alignment = al
                        rs = c["runs"]
                        while rs and not rs[0]["t"].strip(): rs = rs[1:]
                        for k, r in enumerate(rs):
                            for jj, part in enumerate(r["t"].split("\n")):
                                if jj: pa = tf.add_paragraph(); pa.alignment = al
                                if k == 0: part = part.lstrip()
                                if not part: continue
                                run = pa.add_run(); run.text = part
                                run.font.size = Pt(c["fs"] * 0.5); run.font.bold = r["b"]
                                run.font.name = {"JetBrains Mono": "Consolas"}.get(r.get("f"), "Arial")
                                if r["col"]: run.font.color.rgb = rgb(r["col"])
                        j += c["span"]
        m = re.search(r"<aside>(.*?)</aside>", open(f"project/slides/{sid}.html").read(), re.S)
        if m: sl.notes_slide.notes_text_frame.text = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
    b.close()
prs.save("Ambiguity_detection_slides.pptx"); print(len(prs.slides), "slides")
