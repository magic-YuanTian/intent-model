"""Build precision / recall slides in the style of detection.html from .cache/pr_table.json."""
import json, sys
R = json.load(open("/home/yuan/research/intent/.cache/pr_table.json"))
ROWS = [("zero-shot haiku", "Zero-shot, Claude Haiku 5.5", "N/A", ""), ("zero-shot sonnet", "Zero-shot, Claude Sonnet 5.5", "N/A", ""),
        ("zero-shot opus", "Zero-shot, Claude Opus 5.5", "N/A", ""), ("IntentRL-4B", "IntentRL-4B (Qwen3-4B, fine-tuned)", "4.0B", ""),
        ("AIR opus", "AIR (Claude Opus 5.5)", "N/A", ""), ("ours UB10", "Ours w/ DeBERTa-v3-base (original)", "184M", ""),
        ("ours UL10", "Ours w/ DeBERTa-v3-large (original)", "435M", ""), ("ours EB210", "Ours w/ DeBERTa-v3-base (fine-tuned)", "184M", "ours"),
        ("ours EU10", "Ours w/ DeBERTa-v3-large (fine-tuned)", "435M", "ours")]
COLS = ("amb3819", "ambiqt-heldout", "ambiqt-tables", "bird", "pooled")
NOTE = {"P": "Of the questions a system flags, the share that is really ambiguous.",
        "R": "Of the ambiguous questions, the share a system flags."}
for key, sid, title in (("P", "precision", "Precision"), ("R", "recall", "Recall")):
    best = {c: max((R[k][c][key] for k, *_ in ROWS if k in R and c in R[k]), default=None) for c in COLS}
    pend = {k for k, *_ in ROWS if k.startswith("ours U") and k not in R}
    rows = []
    for k, name, par, cls in ROWS:
        cells = []
        for c in COLS:
            if k in pend: cells.append('<td class="num pend">…</td>'); continue
            v = R.get(k, {}).get(c, {}).get(key)
            cells.append('<td class="num"></td>' if v is None else f'<td class="num{" best" if v == best[c] else ""}">{v:.1f}</td>')
        st = ' style="font-weight:400"' if cls else ""
        rows.append(f'<tr{f" class={chr(34)}{cls}{chr(34)}" if cls else ""}><td{st}>{name}</td><td class="num"{st}>{par}</td>{"".join(cells)}</tr>')
    html = f'''<section id="{sid}" data-transition="fade">
<h2>Result: {title.lower()}</h2>
<p class="lead">{title} on the ambiguous class. {NOTE[key]}</p>
<table class="res-s compact rtab" style="transform:translate(0, 30px)">
<tr class="head"><th style="width:30%">Method</th><th style="width:10%" class="num">Parameters</th><th style="width:11%" class="num">AMBROSIA</th><th style="width:12%" class="num">AmbiQT columns</th><th style="width:12%" class="num">AmbiQT tables</th><th style="width:10%" class="num">BIRD</th><th style="width:15%" class="num">Overall (pooled)</th></tr>
{chr(10).join(rows)}
</table>
<aside>{title} of every system on the same complete test sets as the F1 table. {NOTE[key]} Blank cells: not run yet. AIR has so far been run on BIRD only. The zero-shot LLMs are precise on BIRD and AmbiQT tables, and Claude Opus 5.5 has the highest recall overall. IntentRL-4B flags many questions: high recall on AMBROSIA, low precision. Ours keeps both precision and recall high on AMBROSIA and AmbiQT tables; on AmbiQT columns its precision is lower, and on BIRD its recall is lower.</aside>
</section>
'''
    open(f"project/slides/{sid}.html", "w").write(html)
d = json.load(open("project/deck.json")); o = d["order"]
for sid in ("precision", "recall"):
    if sid not in o: o.insert(o.index("detection") + 1 + (sid == "recall"), sid)
json.dump(d, open("project/deck.json", "w"), indent=2); print(o)
