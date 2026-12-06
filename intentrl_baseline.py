"""IntentRL-4B (Saparina & Lapata, arXiv 2511.10453) as an ambiguity detector.

The released checkpoint is run with its own training prompt (config/user_prompt/ambrosia_ambig.yaml
in github.com/saparina/intentRL) and its own parser (<answer> block, ```sql``` blocks). The schema is
given as the database's CREATE TABLE statements. Decoding is greedy. A question counts as ambiguous
when the model returns SQL queries that differ in their base intents; the score is the number of
distinct readings.

    python intentrl_baseline.py dev|heldout
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path

from baselines_amb import items, signature
from base_intents import load_database
from vector_index import CACHE

MODEL = "irisaparina/IntentRL-Ambig-Text2SQL-4B"
PROMPT = (Path(__file__).parent / "data/intentRL_repo/src/config/user_prompt/ambrosia_ambig.yaml")


def template() -> str:
    text = PROMPT.read_text()
    body = text.split("template: |", 1)[1].split("\nvariables:", 1)[0]
    return "\n".join(l[2:] if l.startswith("  ") else l for l in body.splitlines()).strip("\n")


def ddl(name: str) -> str:
    db = load_database(name)
    con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True)
    rows = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL").fetchall()
    return "\n".join(r[0].strip() + ";" for r in rows)


def parse(response: str) -> list[str]:
    m = re.search(r"<answer>([\s\S]*?)</answer>", response)
    block = m.group(1) if m else response
    return [b.strip() for b in re.findall(r"```sql\s*([\s\S]*?)```", block) if b.strip()]


def run(split: str) -> None:
    from vllm import LLM, SamplingParams
    rows = items(split)
    if split == "ambrosia":                 # the CREATE statements are part of AMBROSIA's own prompt context
        pass
    tpl = template()
    schemas = {}
    prompts = []
    for r in rows:
        if r["db"] not in schemas:
            schemas[r["db"]] = ddl(r["db"])
        prompts.append([{"role": "user", "content": tpl.replace("{schema}", schemas[r["db"]]).replace("{question}", r["q"])}])
    llm = LLM(MODEL, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.85)
    outs = llm.chat(prompts, SamplingParams(temperature=0.0, max_tokens=6000))
    raw = {}
    for r, o in zip(rows, outs):
        text = o.outputs[0].text
        sqls = parse(text)
        sigs = {signature(s, r["db"]) for s in sqls} - {None}
        r["score"] = float(len(sigs))
        r["n_sql"] = len(sqls)
        raw[f"{r['db']}|{r['q']}"] = text
    json.dump(rows, open(CACHE / f"bl_rows_intentrl_IntentRL-4B_{split}.json", "w"))
    json.dump(raw, open(CACHE / f"bl_raw_intentrl_{split}.json", "w"))
    amb = [r for r in rows if r["label"]]
    print(f"{split}: {len(rows)} items; flagged (>1 distinct reading) {sum(r['score'] > 1 for r in rows)}; "
          f"on ambiguous {sum(r['score'] > 1 for r in amb)}/{len(amb)}; unparsed {sum(r['n_sql'] == 0 for r in rows)}")


if __name__ == "__main__":
    run(sys.argv[1])
