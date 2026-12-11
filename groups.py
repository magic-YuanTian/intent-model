"""Exclusive intent groups: schema elements that one broader word can stand for.

A group is two or more columns (or tables) that are parallel facets of ONE notion about the SAME
entity: film.director / film.producer ("creator"), or tables head_coach / assistant_coach both
linked to team ("coach"). A question that uses only the broader word has several exclusive
readings (one member, another member, or all of them); a question that names a member has one.

Built offline per database, LLM only here:
  1. propose : go table by table, list column groups and parallel-table groups with the broader
               phrases users would say
  2. complete: show the groups found so far and ask for the ones missed
  3. check   : keep groups whose members are valid and structurally parallel (columns of one
               table, or tables that share a neighbour through foreign keys / same-named columns)

    python groups.py build test|fewshot|spider
    python groups.py coverage test|fewshot       # share of gold ambiguities whose columns fall in one group
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from base_intents import Database, load_database
from pipeline import schema_text
from vector_index import CACHE, _json, chat

MODEL = "gpt-5.4"          # the model of the stored build (2026-11-24, a gateway that no longer exists)
GROUP_TAG = os.environ.get("GROUP_TAG", "")     # a second build of the word groups by another model (rebuild_model.py)


def gp(stem: str, name: str):
    """Cache file of one construction step; with GROUP_TAG the files of that build live in their own directory."""
    if not GROUP_TAG:
        return CACHE / f"{stem}_{name}.json"
    d = CACHE / f"groups_build_{GROUP_TAG}"; d.mkdir(exist_ok=True)
    return d / f"{stem}_{name}.json"

PROPOSE = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Find every GROUP of schema elements that one broader everyday word could stand for, so that a
question using only the broader word leaves open which element is meant. Two shapes:

(a) columns of the SAME table that are different facets of one notion about that table's entity.
    Example: hotel.city and hotel.street_address -> "location", "where it is";
             film.director and film.producer -> "creator", "filmmaker", "who made it";
             job.min_years and job.preferred_years -> "experience", "years required".
(b) TABLES that play parallel roles for the same entity (both linked to the same other table, or
    describing two kinds of the same thing).
    Example: tables head_coach and assistant_coach, both linked to team -> "coach", "coaching staff";
             tables warehouse and store, both linked to shipment -> "destination", "facility".

Do NOT list: the same attribute of different entities (customer.name vs product.name: the
question's subject settles it); id / key columns; a column and the key that points to it.

Work through the schema table by table and consider every pair of non-key columns, then every pair
of tables. Be exhaustive: a database usually has several groups.

For each group give: "kind" ("columns" or "tables"), "members" (columns as "table.column", tables
as "table"), "entity" (what the members describe), and "phrases": 3 to 5 broader words or short
phrases a user might say instead of naming a member. The phrases must NOT contain a member's name.

Return JSON only:
{{"groups": [{{"kind": "columns", "members": ["t.c", "t.c"], "entity": "...", "phrases": ["...", "..."]}}]}}"""

COMPLETE = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

We are listing GROUPS of schema elements that one broader everyday word could stand for:
(a) columns of the same table that are different facets of one notion about the same entity
    (hotel.city / hotel.street_address -> "location"), or
(b) tables that play parallel roles for the same entity (head_coach / assistant_coach -> "coach").
Not groups: the same attribute of different entities, id / key columns.

Groups found so far:
{found}

Go through every table again, and every pair of tables, and list the groups that are MISSING from
the list above. Do not repeat the ones already found. Same output format; return {{"groups": []}}
if nothing is missing.

Return JSON only:
{{"groups": [{{"kind": "columns", "members": ["t.c", "t.c"], "entity": "...", "phrases": ["...", "..."]}}]}}"""


def _neighbours(db: Database) -> dict[str, set]:
    """table -> tables it shares a foreign key or a same-named column with."""
    nb = {t: set() for t in db.tables}
    for fk in db.foreign_keys:
        a, b = tuple(fk) if len(fk) == 2 else (next(iter(fk)),) * 2
        ta, tb = a.split(".")[0], b.split(".")[0]
        if ta in nb and tb in nb:
            nb[ta].add(tb); nb[tb].add(ta)
    names = {}
    for k, c in db.columns.items():
        names.setdefault(c.name, set()).add(c.table)
    for c, ts in names.items():
        for t in ts:
            nb[t] |= ts - {t}
    # a column named like another table (restaurant.sous_chef_id ~ sous_chef) is a link too
    for k, c in db.columns.items():
        for t in db.tables:
            stem = t.rstrip("s")
            if t != c.table and len(stem) >= 4 and stem in c.name.replace("_", ""):
                nb[t].add(c.table); nb[c.table].add(t)
            elif t != c.table and len(stem) >= 4 and stem.replace("_", "") in c.name.replace("_", ""):
                nb[t].add(c.table); nb[c.table].add(t)
    return nb


def _check(db: Database, raw: list[dict]) -> list[dict]:
    nb = _neighbours(db)
    out, seen = [], set()
    for g in raw:
        ms = [str(m).lower().strip() for m in g.get("members", [])]
        phrases = [str(p).strip() for p in g.get("phrases", []) if str(p).strip()]
        if all(m in db.columns for m in ms):
            kind = "columns"
            ts = {db.columns[m].table for m in ms}                   # one table, or parallel tables
            if len(ts) != 1 and not all(a == b or b in nb[a] or (nb[a] & nb[b]) for a in ts for b in ts):
                continue
        elif all(m in db.tables for m in ms):
            kind = "tables"
            ok = all(a == b or b in nb[a] or (nb[a] & nb[b]) for a in ms for b in ms)
            if not ok:
                continue
        else:
            continue
        ms = list(dict.fromkeys(ms))
        if len(ms) < 2 or not phrases or tuple(sorted(ms)) in seen:
            continue
        seen.add(tuple(sorted(ms)))
        out.append({"kind": kind, "members": ms, "entity": str(g.get("entity", "")), "phrases": phrases})
    return out


def groups(name: str) -> list[dict]:
    path = gp("groups", name)
    if path.exists():
        return json.load(open(path))
    db = load_database(name)
    schema, fks = schema_text(db)
    try:
        raw = _json(chat(PROPOSE.format(db=name, schema=schema, fks=fks), model=MODEL, max_tokens=6000)).get("groups", [])
        found = "\n".join(f"- {', '.join(map(str, g.get('members', [])))}: {', '.join(map(str, g.get('phrases', [])))}" for g in raw) or "(none)"
        raw += _json(chat(COMPLETE.format(db=name, schema=schema, fks=fks, found=found), model=MODEL, max_tokens=6000)).get("groups", [])
    except Exception as e:
        print(name, "failed", type(e).__name__, file=sys.stderr)
        return []
    out = _check(db, raw)
    json.dump({"raw": raw, "kept": out}, open(gp("groups_raw", name), "w"), indent=1)
    json.dump(out, open(path, "w"), indent=1)
    return out


LOOKALIKE_FLOOR = 0.9      # strength above which two elements count as "the same thing" (chosen on AmbiQT dev)


def space(name: str) -> list[dict]:
    """All exclusive groups of a database, one format, from the two offline passes:
      facet     : different facets / parallel kinds under one broader word        (groups(), above)
      lookalike : elements that store the same information under different names  (confusable.py)
      siblings  : two tables the same table points to, one word can mean either   (siblings.py)
    A group found by both keeps the facet phrases and is marked "both"."""
    import confusable
    db = load_database(name)
    out = {tuple(sorted(g["members"])): dict(g, source="facet") for g in groups(name)}
    if os.environ.get("GROUP_ONLY") == "1":             # only the proposed word groups of this build (rebuild_model.py)
        return list(out.values())
    look = [(g["columns"], g["strength"], "columns") for g in confusable.schema_groups(db)]
    cross = confusable.cross_groups(db)
    look += [(g["columns"], g["strength"], "columns") for g in cross.get("columns", [])]
    look += [(g["tables"], g["strength"], "tables") for g in cross.get("tables", [])]
    for ms, strength, kind in look:
        ms = list(dict.fromkeys(str(m).lower() for m in ms))
        if strength < LOOKALIKE_FLOOR or len(ms) < 2:
            continue
        if not all((m in db.columns) if kind == "columns" else (m in db.tables) for m in ms):
            continue
        key = tuple(sorted(ms))
        if key in out:
            out[key]["source"] = "both"
        else:
            out[key] = {"kind": kind, "members": ms, "entity": "", "phrases": [], "source": "lookalike"}
    import siblings                                    # sibling references (structural, judged offline)
    for g in siblings.load(name):
        key = tuple(sorted(g["members"]))
        if key not in out and all(m in db.tables for m in g["members"]):
            out[key] = dict(g)
    if os.environ.get("CROSS", "0") == "1":             # cross-table groups: off until the reading model is trained on them
        import cross
        for g in cross.candidates(db):
            out.setdefault(tuple(sorted(g["members"])), g)
    return list(out.values())


VERIFY = """A user asks questions about this database in plain English without seeing the schema.

Database: {db}
Schema (table: column (type) [sample values]):
{schema}
Relationships: {fks}

Below are candidate GROUPS: schema elements (columns, or whole tables) that one broader everyday
word might stand for. Judge each group strictly. For a group to be real, ALL of these must hold:
  1. the members are the same KIND of thing about the same entity, so either could be the answer
     to the same question (two kinds of contact detail, two roles of staff, two names of one thing);
  2. there is a natural everyday word that covers all of them and that a user would really use
     in a question without saying which member they mean;
  3. a user who says that word could be satisfied by any one member alone.
It is NOT a real group when: the members are different entities or a parent and its child
(city / country, order / customer); one member is a detail of the other; the "broader word" is
only a catch-all such as "details", "information", "profile", "record"; the members answer
different questions (a name and a date, a title and its text).

For each group give "strength" from 0 to 1: how often a question that uses the broader word
would leave it truly open which member is meant (1.0 = nearly always, 0.5 = sometimes,
0.0 = never), and the single best broader word.

Groups:
{groups}

Return JSON only: {{"groups": [{{"n": <group number>, "strength": <0..1>, "word": "..."}}]}}"""


def verified(name: str) -> list[dict]:
    """space() with an LLM-judged strength per group (one call per database, cached per group)."""
    path = gp("groups_verify", name)
    done = json.load(open(path)) if path.exists() else {}
    gs = space(name)
    key = lambda g: "|".join(sorted(g["members"]))
    todo = [g for g in gs if key(g) not in done]
    if todo:
        db = load_database(name)
        schema, fks = schema_text(db)
        lst = "\n".join(f"{i + 1}. {g['kind']}: {', '.join(g['members'])}" +
                        (f"   (suggested words: {', '.join(g['phrases'])})" if g["phrases"] else "")
                        for i, g in enumerate(todo))
        try:
            raw = _json(chat(VERIFY.format(db=name, schema=schema, fks=fks, groups=lst), model=MODEL, max_tokens=6000)).get("groups", [])
            for x in raw:
                try:
                    done[key(todo[int(x["n"]) - 1])] = {"strength": float(x.get("strength", 0)), "word": str(x.get("word", ""))}
                except Exception:
                    pass
            json.dump(done, open(path, "w"), indent=1)
        except Exception as e:
            print(name, "verify failed", type(e).__name__, file=sys.stderr)
    return [dict(g, strength=done.get(key(g), {}).get("strength", 0.5), word=done.get(key(g), {}).get("word", "")) for g in gs]


def recheck(name: str) -> list[dict]:
    """Re-apply the structural check to the cached LLM proposals (no LLM call)."""
    p = gp("groups_raw", name)
    if not p.exists():
        return groups(name)
    out = _check(load_database(name), json.load(open(p))["raw"])
    json.dump(out, open(gp("groups", name), "w"), indent=1)
    return out


def names_of(which: str) -> list[str]:
    import either_both
    return either_both.group(which)


def gold_split(r: dict, db: Database):
    """The elements the first two gold readings disagree on: (only in A, only in B)."""
    from coverage import decompose
    qs = r["gold_queries"].split("\n\n")
    sets = []
    for q in qs[:2]:
        at = decompose(q, db)[0]
        sets.append({x for a in at for x in a[1:] if isinstance(x, str) and "." in x})
    return sets[0] - sets[1], sets[1] - sets[0]


def covers(members: list[str], a: set, b: set) -> bool:
    hit = lambda m, side: any(m == c or m == c.split(".")[0] for c in side)
    ma = {m for m in members if hit(m, a)}
    mb = {m for m in members if hit(m, b)}
    return bool(ma and mb and len(ma | mb) >= 2 and (ma - mb or mb - ma or len(ma) >= 2))


def coverage(which: str, source: str = "groups") -> None:
    import ambrosia
    rows = [r for r in ambrosia.test_rows(split="test" if which == "test" else "few_shot_examples") if r["label"]]
    n = hit = 0
    per_db, miss = [], []
    for name in sorted({r["db"] for r in rows}):
        db = load_database(name)
        if source == "groups":
            gs = [g["members"] for g in groups(name)]
        else:
            gs = [list((c.get("only") or {}).keys()) for c in json.load(open(CACHE / f"eitherboth_{name}.json"))]
        per_db.append(len(gs))
        for r in rows:
            if r["db"] != name:
                continue
            try:
                a, b = gold_split(r, db)
            except Exception:
                continue
            if not a or not b:
                continue
            n += 1
            ok = any(covers(g, a, b) for g in gs)
            hit += ok
            if not ok:
                miss.append((name, r["question"], sorted(a), sorted(b)))
    print(f"{which} [{source}]: {hit}/{n} = {hit / max(n, 1):.1%} of ambiguous questions covered; "
          f"{sum(per_db) / len(per_db):.1f} groups per database")
    for m in miss[:8]:
        print("   missed:", m)


if __name__ == "__main__":
    if sys.argv[1] == "recheck":
        res = [recheck(n) for n in names_of(sys.argv[2])]
        print(len(res), "databases;", sum(len(r) for r in res), "groups")
    elif sys.argv[1] == "verify":
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(verified, names_of(sys.argv[2])))
        import collections
        c = collections.Counter(round(g["strength"], 1) for r in res for g in r)
        print(len(res), "databases;", sorted(c.items()))
    elif sys.argv[1] == "build":
        with ThreadPoolExecutor(16) as ex:
            res = list(ex.map(groups, names_of(sys.argv[2])))
        print(len(res), "databases;", sum(len(r) for r in res), "groups")
    else:
        coverage(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "groups")
