"""AMBROSIA scope / attachment, official TEST part (never inspected during development), matching triggers only.
Registers the databases on first run.    python eval_scope_test.py"""
import json, shutil
import ambrosia as A, eval_kinds as EK
from vector_index import CACHE

if __name__ == "__main__":
    rows = A.test_rows(types=("scope", "attachment"), split="test")
    metas = {d["db_id"]: d for d in json.load(open(A.ROOT / "tables.json"))}
    new = 0
    for r in rows:
        if r["db"] not in metas:
            d = A.ROOT / "database" / r["db"]; d.mkdir(exist_ok=True)
            dst = d / f"{r['db']}.sqlite"; shutil.copy(A.SRC / r["db_file"], dst)
            metas[r["db"]] = A.tables_json(r["db"], dst); new += 1
    if new:
        json.dump(list(metas.values()), open(A.ROOT / "tables.json", "w"), indent=1)
    print(len(rows), "questions,", len({r["db"] for r in rows}), "databases,", new, "newly registered", flush=True)
    F = EK.cached("scope_att_test", lambda: EK.feats([(r["db"], r["question"]) for r in rows]))
    for typ, ok in EK.CHANNEL.items():
        rs = [r for r in rows if r["ambig_type"] == typ]
        has = sum(any(ok(t) for t in F[(r["db"], r["question"])]["triggers"]) for r in rs if r["label"]) / max(sum(r["label"] for r in rs), 1)
        EK.line(f"{typ} test ({100 * has:.0f}% have a trigger)", [r["label"] for r in rs],
                [max([t["open"] for t in F[(r["db"], r["question"])]["triggers"] if ok(t)], default=0.0) for r in rs])
