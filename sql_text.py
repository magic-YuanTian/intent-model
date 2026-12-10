"""Training rows with the readings of rule groups written as SQL templates (components.py) instead of text.

Rows are [question, group text, label] without the database, so the text is looked up: every rule group of every
known database, under every rule setting used for training, gives old text -> new text.  Word-group rows
("E any: words ; readings: a | b") are converted from their members directly.

    python sql_text.py build <in.json> <sql|both>     # -> <in>_<mode>.json
"""
import json, os, sys
import components as CP, trigger_data as TD, triggers as TR
from base_intents import load_database, find_meta, _META
from vector_index import CACHE


def table(mode):
    find_meta("world_1"); out = {}
    for name in sorted(_META):
        try:
            db = load_database(name)
        except Exception:
            continue
        for gaps, split, al in (("0", "1", False), ("2", "1", False), ("2", "1", True), ("0", "0", False)):
            os.environ["TRIG_GAPS"], os.environ["TRIG_SPLIT"] = gaps, split
            try:
                ts = TR.triggers(db, all_links=al)
            except Exception:
                continue
            for t in ts:
                k = TD.text(t)
                if k in out: continue
                try:
                    q = CP.templates(db, t)
                except Exception:
                    q = None
                if q and len(q) == len(t["readings"]): out[k] = CP.model_text(t, q, mode)
    return out


def build(src, mode):
    R = json.load(open(src)); M = table(mode); n = dict(mapped=0, members=0, kept=0); out = []
    for q, text, y in R:
        if text in M:
            new = M[text]; n["mapped"] += 1
        else:
            head, _, rd = text.partition(" ; readings: "); ms = rd.split(" | ")
            if head.startswith("E any") and all(" " not in m.strip() for m in ms):
                sql = [f"SELECT {m} FROM {m.split('.')[0]}" if "." in m else f"SELECT * FROM {m}" for m in ms]
                new = CP.model_text(dict(kind="E", slot="any", name=head[len("E any: "):], readings=ms), sql, mode); n["members"] += 1
            else:
                new = text; n["kept"] += 1
        out.append([q, new, y])
    dst = src.replace(".json", f"_{mode}.json"); assert not os.path.exists(dst), dst
    json.dump(out, open(dst, "w"))
    print(dst, n, "| distinct texts kept as they were:", len({t for (_, t, _), (_, t2, _) in zip(R, out) if t == t2}))
    import collections
    print(collections.Counter(t.split(";")[0][:40] for (_, t, _), (_, t2, _) in zip(R, out) if t == t2).most_common(8))


if __name__ == "__main__":
    {"build": build}[sys.argv[1]](*sys.argv[2:])
