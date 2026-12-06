"""The intent space of a database as one typed graph (no LLM, no model; reads the groups and probes already built).

Nodes   table | column | concept (a cue word or phrase) | decision (an exclusive group) | reading (one member of a decision)
Edges   column -in-> table            table -fk-> table
        concept -evokes-> decision    decision -has-> reading     reading -uses-> column | table
        decision -involves-> column | table   (rule groups: the elements the rule was instantiated on)
        decision -same_probes-> decision      (two decisions share two probe queries: duplicates)
A decision carries its type, its source (schema rule or LLM word group) and whether it is ACTIVE (probes return different
results on the current data).  A reading carries its probe query.  An intent of a question is one reading per decision it
touches; the question is ambiguous when it touches an active decision without choosing a reading.

    python intent_graph.py export <db>          # -> .cache/intent_graph/<db>.json
    python intent_graph.py stats [bird|all]     # size, schema coverage and duplicates per source of databases
    python intent_graph.py gaps                 # written ambiguous questions without a group: are their elements in the graph?
"""
import collections, json, sys
import numpy as np
from vector_index import CACHE

ACTIVE = ("different", "different, one empty", "partly same")


def groups_of(db):
    for f in ("group_probes_bird.json", "group_probes.json"):
        P = json.load(open(CACHE / f))
        if db in P:
            return P[db]
    raise KeyError(db)


def build(db_name, groups=None, db=None):
    import group_probes as GP
    from base_intents import load_database
    db = db or load_database(db_name); groups = groups_of(db_name) if groups is None else groups
    N, E = {}, []
    for t in db.tables:
        N["t:" + t] = dict(type="table", name=t)
    for k, c in db.columns.items():
        N["c:" + k] = dict(type="column", name=k); E.append(("c:" + k, "in", "t:" + c.table))
    for a, b in getattr(db, "foreign_keys", []) or []:
        ta, tb = (db.columns[a].table, db.columns[b].table) if a in db.columns and b in db.columns else (None, None)
        if ta and tb and ta != tb:
            E.append(("t:" + ta, "fk", "t:" + tb))
    el = lambda m: ("c:" + m) if m in db.columns else ("t:" + m) if m in db.tables else None
    probes = {}
    for i, g in enumerate(groups):
        d = f"d:{i}"; word = g["source"] != "schema rule"
        N[d] = dict(type="decision", name=g["name"], kind=GP.typ(g), source=g["source"], outcome=g["outcome"], active=g["outcome"] in ACTIVE)
        cues = [g["name"]] + [p for p in g.get("phrases", []) if p]
        for cue in dict.fromkeys(str(c).lower().strip() for c in cues if str(c).strip()):
            if word:                                              # rule groups are evoked by a construction, not by one word
                N.setdefault("w:" + cue, dict(type="concept", name=cue)); E.append(("w:" + cue, "evokes", d))
        for j, r in enumerate(g["readings"]):
            rid = f"r:{i}.{j}"; pq = (g.get("probes") or [None] * len(g["readings"]))
            N[rid] = dict(type="reading", name=str(r), probe=pq[j] if j < len(pq) else None); E.append((d, "has", rid))
            if word and el(r):
                E.append((rid, "uses", el(r)))
        for m in g["members"]:
            if el(m):
                E.append((d, "involves", el(m)))
        probes[d] = set(g.get("probes") or [])
    ds = [d for d in probes if N[d]["active"]]
    for i, a in enumerate(ds):
        for b in ds[i + 1:]:
            if len(probes[a] & probes[b]) >= 2:
                E.append((a, "same_probes", b))
    return dict(db=db_name, nodes=N, edges=E)


def covered(G, active_only=True):
    """Columns and tables that some decision involves (a column also covers its table)."""
    N = G["nodes"]; out = set()
    for a, r, b in G["edges"]:
        if r == "involves" and (N[a]["active"] or not active_only):
            out.add(b)
            if b.startswith("c:"):
                out.add("t:" + b[2:].split(".")[0])
    return out


def export(db):
    G = build(db); d = CACHE / "intent_graph"; d.mkdir(exist_ok=True)
    json.dump(G, open(d / f"{db}.json", "w"), indent=1)
    c = collections.Counter(n["type"] for n in G["nodes"].values()); e = collections.Counter(r for _, r, _ in G["edges"])
    print(db, dict(c), dict(e), "->", d / f"{db}.json")


def stats(which="bird"):
    P = json.load(open(CACHE / ("group_probes_bird.json" if which == "bird" else "group_probes.json")))
    src = lambda n: "BIRD" if n.startswith("bird__") else "AMBROSIA" if n.startswith("amb__") else "AmbiQT variants" if "__" in n else "Spider"
    A = collections.defaultdict(lambda: collections.defaultdict(list))
    for db in sorted(P):
        try:
            G = build(db, P[db])
        except Exception as e:
            print(db, "skipped", type(e).__name__); continue
        N = G["nodes"]; c = collections.Counter(n["type"] for n in N.values()); cov = covered(G); a = A[src(db)]
        cols = [k for k in N if k.startswith("c:")]; tabs = [k for k in N if k.startswith("t:")]
        act = [k for k, n in N.items() if n["type"] == "decision" and n["active"]]
        a["tables"].append(len(tabs)); a["columns"].append(len(cols)); a["decisions"].append(c["decision"]); a["active"].append(len(act))
        a["readings"].append(c["reading"]); a["concepts"].append(c["concept"])
        a["col cov"].append(np.mean([k in cov for k in cols])); a["tab cov"].append(np.mean([k in cov for k in tabs]))
        a["dup"].append(sum(r == "same_probes" for _, r, _ in G["edges"]))
        per = collections.Counter(b for x, r, b in G["edges"] if r == "involves" and N[x]["active"] and b.startswith("c:"))
        a["dec per covered col"].append(np.mean(list(per.values())) if per else 0)
    keys = ["tables", "columns", "decisions", "active", "readings", "concepts", "col cov", "tab cov", "dec per covered col", "dup"]
    print(f"{'databases':24s} {'n':>4s} " + " ".join(f"{k[:12]:>12s}" for k in keys))
    for s, a in A.items():
        print(f"{s:24s} {len(a['tables']):4d} " + " ".join(f"{np.mean(a[k]):12.2f}" for k in keys))


def matched(tag):
    """Written ambiguous questions of a set with has-a-group (every matching round), as in site_coverage.score."""
    import offline_llm as OL, site_coverage as SC
    Q = [r for r in SC.questions(tag) if r["label"]]; M = OL.collect(f"cover_match_{tag}"); S = json.load(open(CACHE / f"cover_sites_{tag}.json"))
    rounds = [(json.load(open(p)), OL.collect(t)) for p, t in SC._rounds(tag)]
    by = collections.defaultdict(list)
    for r in Q:
        by[r["db"]].append(r)
    for db, rs in by.items():
        for i, r in enumerate(rs):
            s = ((M.get(db) or {}).get(str(i + 1)) or {}).get("site"); r["has"] = isinstance(s, int) and 1 <= s <= len(S[db])
        for S2, M2 in rounds:
            for j, i in enumerate(S2.get(db, {}).get("questions", [])):
                s = (((M2.get(db) or {}).get(str(j + 1))) or {}).get("site")
                if isinstance(s, int) and 1 <= s <= len(S2[db]["sites"]):
                    rs[i]["has"] = True
    return Q


def gaps():
    """For a question without a group: were its elements in the graph (decision type missing) or outside it (region missing)?"""
    from base_intents import load_database
    c = collections.Counter(); ex = collections.defaultdict(list)
    for tag in ("bird", "fresh", "pilot"):
        Q = matched(tag); G = {}
        for r in Q:
            db = r["db"]
            if db not in G:
                try:
                    d = load_database(db); G[db] = (d, covered(build(db, db=d)), covered(build(db, db=d), False))
                except Exception:
                    G[db] = None
            if G[db] is None:
                continue
            d, cov, cov_all = G[db]; els = []
            for e in r["elements"]:
                e = str(e).lower().strip(); k = ("c:" + e) if e in d.columns else ("t:" + e) if e in d.tables else None
                if k:
                    els.append(k)
            if not els:
                c[tag, r["has"], "no element resolved"] += 1; continue
            f = np.mean([k in cov for k in els]); where = "all elements in an active decision" if f == 1 else "some" if f > 0 else "none"
            c[tag, r["has"], where] += 1; c[tag, r["has"], "n"] += 1; c["all", r["has"], where] += 1; c["all", r["has"], "n"] += 1
            c["kind " + r["kind"], r["has"], where] += 1; c["kind " + r["kind"], r["has"], "n"] += 1
            if not r["has"]:
                ex[where].append(f"[{r['kind']}] {db}: {r['q']}  {r['elements']}")
    print(f"{'questions':12s} {'has a group':>12s} {'n':>4s}   elements of the question inside an active decision:  all   some   none")
    for s in ("bird", "fresh", "pilot", "all", "kind E", "kind O", "kind X"):
        for h in (True, False):
            n = c[s, h, "n"]
            if n:
                print(f"{s:12s} {str(h):>12s} {n:4d}   {'':52s} " + "  ".join(f"{100 * c[s, h, w] / n:4.0f}%" for w in ("all elements in an active decision", "some", "none")))
    for w, xs in ex.items():
        print(f"\nwithout a group, {w}: {len(xs)}")
        for x in xs[:6]:
            print("   ", x[:230])


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
