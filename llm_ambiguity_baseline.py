"""LLM baseline for ambiguity detection on the AmbiQT-style set: the LLM reads the full schema and
the question and says whether the question has more than one reasonable reading on this schema."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from base_intents import load_database
from pipeline import schema_text
from vector_index import CACHE, _json, chat

PROMPT = """Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

A user who cannot see this schema asks:
"{q}"

Is the question ambiguous on this schema, i.e. are there two or more different columns or tables
that the user's words could equally well refer to, giving different valid SQL queries?
Return JSON only: {{"ambiguous": true or false}}"""

def run(model):
    path = CACHE / f"llm_ambiguity_{model}.json"
    rows = json.load(open(CACHE / "ambiqt_rows_schema_full_0.9_x1.json"))
    if path.exists():
        pred = json.load(open(path))
    else:
        text = {}
        def one(r):
            if r["db"] not in text:
                text[r["db"]] = schema_text(load_database(r["db"]))
            s, f = text[r["db"]]
            try:
                return bool(_json(chat(PROMPT.format(db=r["db"], schema=s, fks=f, q=r["q"]), model=model, max_tokens=1500)).get("ambiguous"))
            except Exception:
                return None
        for d in sorted({r["db"] for r in rows}):
            text[d] = schema_text(load_database(d))
        with ThreadPoolExecutor(12) as pool:
            pred = list(pool.map(one, rows))
        json.dump(pred, open(path, "w"))
    y = np.array([r["ambiguous"] for r in rows]); p = np.array([bool(x) for x in pred])
    tp = (p & y).sum()
    print(f"{model}: n={len(y)} failed={sum(x is None for x in pred)} accuracy {(p == y).mean():.1%}  flagged {p.mean():.1%}  "
          f"precision {tp / max(p.sum(), 1):.1%}  recall {tp / y.sum():.1%}")
    # reference points on the same questions
    for k, name in (("H_amb", "ours, threshold 0.2"),):
        q = np.array([r[k] for r in rows]) > 0.2
        print(f"{name}: accuracy {(q == y).mean():.1%}")
    hm = np.array([r["H_model"] for r in rows])
    best = max(((hm > t) == y).mean() for t in np.unique(hm))
    print(f"model entropy, best possible threshold: accuracy {max(best, (~y).mean()):.1%};  always 'clear': {(~y).mean():.1%}")

if __name__ == "__main__":
    run(sys.argv[1])
