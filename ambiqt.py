"""Ambiguity test built from AmbiQT (column-synonym ambiguity, Bhaskar et al. 2023).

AmbiQT replaces one column of a Spider database by two synonymous columns, so every question
that uses the column has two valid SQL queries, while all other questions stay unambiguous.
For each chosen (database, table, column) a physical copy of the database is made with the two
synonym columns, the normal offline pipeline is run on the copy (schema -> catalogue -> probe),
and we ask: is the entropy higher for the questions that use the doubled column?

    python ambiqt.py make        # create the modified databases
    python ambiqt.py build       # LLM catalogues for them (styled.py)
    python ambiqt.py eval
"""
from __future__ import annotations

import collections
import copy
import json
import shutil
import sqlite3
import sys
from pathlib import Path

from base_intents import EXTRA_ROOTS, SPIDER

ROOT = EXTRA_ROOTS[0]
AMBIQT = Path(__file__).parent / "data" / "AmbiQT" / "benchmark" / "col-synonyms" / "validation.json"
DBS = ["concert_singer", "pets_1", "car_1", "world_1", "flight_2"]
PER_DB = 3


def choose(dbs=None, per_db=PER_DB, seed=None) -> list[dict]:
    """Single-column replacements of AmbiQT: the most frequent ones per database, or, with a seed,
    a random sample per database (used for the held-out check)."""
    import random
    dbs = dbs or DBS
    rows = json.load(open(AMBIQT))
    cnt = collections.Counter()
    for x in rows:
        if x["db_id"] in dbs:
            (t, m), = x["extra_map"].items()
            (c, syn), = m.items()
            cnt[(x["db_id"], t.lower(), c.lower(), tuple(s.lower() for s in syn))] += 1
    out, per = [], collections.Counter()
    items = cnt.most_common()
    if seed is not None:
        items = sorted(items); random.Random(seed).shuffle(items)
    for (db, t, c, syn), n in items:
        if per[db] < per_db:
            per[db] += 1
            out.append(dict(db=db, table=t, column=c, synonyms=list(syn), n=n, name=f"{db}__{t}__{c}"))
    return out


def make(mods=None, out="modifications.json") -> None:
    (ROOT / "database").mkdir(parents=True, exist_ok=True)
    spider = {d["db_id"]: d for d in json.load(open(SPIDER / "tables.json"))}
    metas, done = [], []
    for m in mods or choose():
      try:
            meta = copy.deepcopy(spider[m["db"]])
            meta["db_id"] = m["name"]
            ti = [t.lower() for t in meta["table_names_original"]].index(m["table"])
            ci = next(i for i, (tt, c) in enumerate(meta["column_names_original"])
                      if tt == ti and c.lower() == m["column"])
            orig = meta["column_names_original"][ci][1]
            s1, s2 = m["synonyms"]
            meta["column_names_original"][ci] = [ti, s1]
            meta["column_names"][ci] = [ti, s1.replace("_", " ")]
            last = max(i for i, (tt, _) in enumerate(meta["column_names_original"]) if tt == ti)
            # the second synonym is inserted right after the last column of the table
            for key, val in (("column_names_original", [ti, s2]), ("column_names", [ti, s2.replace("_", " ")])):
                meta[key].insert(last + 1, val)
            meta["column_types"].insert(last + 1, meta["column_types"][ci])
            shift = lambda i: i + 1 if i > last else i
            meta["foreign_keys"] = [[shift(a), shift(b)] for a, b in meta["foreign_keys"]]
            meta["primary_keys"] = [shift(i) if isinstance(i, int) else [shift(j) for j in i]
                                    for i in meta["primary_keys"]]
            d = ROOT / "database" / m["name"]
            d.mkdir(exist_ok=True)
            dst = d / f"{m['name']}.sqlite"
            shutil.copy(SPIDER / "database" / m["db"] / f"{m['db']}.sqlite", dst)
            con = sqlite3.connect(dst)
            tname = meta["table_names_original"][ti]
            decl = con.execute(f'SELECT type FROM pragma_table_info("{tname}") WHERE lower(name) = ?',
                               (m["column"],)).fetchone()[0] or "TEXT"
            con.execute("PRAGMA foreign_keys = OFF")
            con.execute("PRAGMA legacy_alter_table = ON")
            con.execute(f'ALTER TABLE "{tname}" RENAME COLUMN "{orig}" TO "{s1}"')
            con.execute(f'ALTER TABLE "{tname}" ADD COLUMN "{s2}" {decl}')
            con.execute(f'UPDATE "{tname}" SET "{s2}" = "{s1}"')
            con.commit(); con.close()
            metas.append(meta)
            print("made", m["name"], "->", s1, s2, f"({m['n']} AmbiQT examples)")
      except Exception as e:
        print("skipped", m["name"], type(e).__name__, e)
        continue
      done.append(m)
    old = json.load(open(ROOT / "tables.json")) if (ROOT / "tables.json").exists() else []
    new = {d["db_id"] for d in metas}
    json.dump([d for d in old if d["db_id"] not in new] + metas, open(ROOT / "tables.json", "w"), indent=1)
    json.dump(done, open(ROOT / out, "w"), indent=1)


def evaluate(source: str = "schema", cat: str = "full", floor: float = 0.1, use_xenc: str = "1",
             mods_file: str = "modifications.json") -> None:
    import numpy as np
    import structure
    from ambiguity import ambiguity, model_entropy
    from confusable import atom_alternatives
    from coverage import decompose
    from final import calibrator
    from hybrid import load
    from pipeline import auroc
    from predict import CATALOGUES
    from stack import features
    floor = float(floor)
    from final import with_xenc
    use_xenc = str(use_xenc) == "1"
    prep = with_xenc if use_xenc else (lambda d: d)
    nets, cal = calibrator(cat, use_xenc=use_xenc)
    dev = json.load(open(SPIDER / "dev.json"))
    prob = lambda d: np.mean([c(features(d, nets)) for c in cal], 0)
    base, orig = {}, {}
    mods = json.load(open(ROOT / mods_file))
    for db in sorted({m["db"] for m in mods}):         # the same questions on the ORIGINAL database
        d = orig[db] = prep(load(db, CATALOGUES[cat], canon=True))
        P = prob(d)
        h, _ = ambiguity(P, atom_alternatives(db, d["atoms"], source, floor))
        base[db] = {q: (float(a), float(b)) for (q, _), a, b in zip(d["gold"], h, model_entropy(P))}
    rows = []
    print(f"{'modified database':38s} {'n':>4s} {'ambig':>6s} | {'H_amb: ambig':>12s} {'clear':>6s} {'AUROC':>6s} "
          f"{'AUROC d':>8s} {'located':>8s} | {'H_model AUROC':>13s}")
    for m in mods:
        qs = [(r["question"], r["query"]) for r in dev if r["db_id"] == m["db"]]
        target = f"{m['table']}.{m['column']}"
        d = prep(load(m["name"], CATALOGUES[cat], canon=True, questions=qs))
        P = prob(d)
        W = atom_alternatives(m["name"], d["atoms"], source, floor)
        H, where = ambiguity(P, W)
        Hm = model_entropy(P)
        syn = {f"{m['table']}.{s}" for s in m["synonyms"]}
        sub = []
        for i, (q, sql) in enumerate(qs):
            try:
                atoms = decompose(sql, orig[m["db"]]["db"])[0]
            except Exception:
                continue
            a = d["atoms"][where[i]]
            sub.append(dict(db=m["name"], q=q, sql=sql, ambiguous=any(x[0] != "join" and x[-1] == target for x in atoms),
                            H_amb=float(H[i]), H_model=float(Hm[i]),
                            dH_amb=float(H[i] - base[m["db"]][q][0]), dH_model=float(Hm[i] - base[m["db"]][q][1]),
                            atom=a, options=[d["atoms"][j] for j in np.flatnonzero(W[where[i]])],
                            located=a[-1] in syn))
        rows += sub
        y = [r["ambiguous"] for r in sub]
        A = [r for r in sub if r["ambiguous"]]; B = [r for r in sub if not r["ambiguous"]]
        mean = lambda xs, k: np.mean([x[k] for x in xs]) if xs else float("nan")
        print(f"{m['name']:38s} {len(sub):4d} {len(A):6d} | {mean(A, 'H_amb'):12.2f} {mean(B, 'H_amb'):6.2f} "
              f"{auroc([r['H_amb'] for r in sub], y):6.3f} {auroc([r['dH_amb'] for r in sub], y):8.3f} "
              f"{mean(A, 'located'):8.1%} | {auroc([r['H_model'] for r in sub], y):13.3f}")
    y = np.array([r["ambiguous"] for r in rows])
    print(f"\nALL n={len(rows)}, ambiguous {y.sum()}   (alternatives from: {source}, strength floor {floor}, catalogue {cat})")
    for k, name in (("H_model", "model entropy (sum of binary entropies)"),
                    ("dH_model", "model entropy, increase over the original database"),
                    ("H_amb", "ambiguity entropy"),
                    ("dH_amb", "ambiguity entropy, increase over the original database")):
        print(f"  AUROC ambiguous vs clear, {name}: {auroc([r[k] for r in rows], y):.3f}")
    s = np.array([r["H_amb"] for r in rows])
    for t in (0.1, 0.2, 0.3, 0.4):
        pred = s > t
        print(f"  H_amb > {t}: flagged {pred.mean():.1%}, precision {y[pred].mean():.1%}, recall {pred[y].mean():.1%}")
    A = [r for r in rows if r["ambiguous"]]
    print(f"  ambiguous questions where the flagged atom is on a synonym column: {np.mean([r['located'] for r in A]):.1%}")
    o = np.array([v[0] for b in base.values() for v in b.values()])
    print(f"  original databases ({len(o)} questions): mean H_amb {o.mean():.3f}; share above 0.2: {(o > 0.2).mean():.1%}")
    json.dump(rows, open(structure.CACHE / (f"ambiqt_rows_{source}_{cat}_{floor}_x{int(use_xenc)}" + ("" if mods_file == "modifications.json" else "_heldout") + ".json"), "w"), indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "make":
        make()
    elif cmd == "make_heldout":
        dev = sorted({r["db_id"] for r in json.load(open(SPIDER / "dev.json"))} - set(DBS))
        make(choose(dev, per_db=2, seed=0), out="modifications_heldout.json")
    elif cmd == "build_heldout":
        import styled
        for m in json.load(open(ROOT / "modifications_heldout.json"))[int(sys.argv[2])::int(sys.argv[3])]:
            try:
                styled.full(m["name"])
            except Exception as e:
                print(m["name"], "FAILED", type(e).__name__, e)
    elif cmd == "build":
        import styled
        for m in json.load(open(ROOT / "modifications.json"))[int(sys.argv[2])::int(sys.argv[3])]:
            styled.build(m["name"])
    else:
        evaluate(*sys.argv[2:])
