"""Free analysis of what fires on BIRD dev (no LLM, no GPU; reads .cache/bird_feats.pkl).

    python -I bird_fa.py touch     # per firing group: how many of its elements does the reference SQL use?
    python -I bird_fa.py types     # per group type: flags it causes on BIRD dev, recall it gives on the written questions
    python -I bird_fa.py judged    # the same split on the 60 judged flags (does "SQL uses no element" predict a false alarm?)
"""
import collections, json, pickle, re, sys
import numpy as np
from vector_index import CACHE

BAD = ("same",)


def sql_columns(sql, db):
    """Set of "table.column" (lower case) and tables the reference SQL uses."""
    import sqlglot
    from sqlglot import exp
    cols_of = collections.defaultdict(set)
    for c in db.columns.values():
        cols_of[c.table].add(c.name)
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        tree = None
    used, tabs = set(), set()
    if tree is None:                                             # fall back to tokens
        tok = set(re.findall(r"[a-z_0-9]+", sql.lower()))
        tabs = {t for t in cols_of if t in tok}
        return {f"{t}.{c}" for t in tabs for c in cols_of[t] if c in tok or c in sql.lower()}, tabs
    alias = {}
    for t in tree.find_all(exp.Table):
        n = t.name.lower(); tabs.add(n); alias[(t.alias or t.name).lower()] = n
    for c in tree.find_all(exp.Column):
        n = c.name.lower(); q = (c.table or "").lower()
        if q and alias.get(q) in cols_of:
            used.add(f"{alias[q]}.{n}")
        else:
            used |= {f"{t}.{n}" for t in tabs if n in cols_of.get(t, ())}
    return used, tabs


def load():
    import bird_eval as BE, filter_eval as FE, group_probes as GP
    from base_intents import load_database
    R = BE.rows(); F = pickle.load(open(BE.OUT, "rb")); P = json.load(open(CACHE / "group_probes_bird.json"))
    FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()})
    info = {db: ({tuple(g["members"]): g for g in gs if g["source"] != "schema rule"}, {g["name"]: g for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()}
    ev = {("bird__" + x["db_id"], x["question"]): x for x in json.load(open(BE.DEV))}
    dbs = {db: load_database(db) for db in P}
    return R, F, info, ev, dbs, FE, GP


def firing(f, db, info, FE, GP):
    """[(score, type, elements, label)] of every group that fires on this question (probe filter on)."""
    import curve as C
    f = FE.cut(f, db, BAD); out = []
    for g, d in zip(f["groups"], C.all_groups(f)):
        s = min(d["open"], d["strength"])
        if s >= .5:
            out.append((s, "word group", list(g["members"]), " | ".join(g["members"])))
    for t in f["triggers"]:
        if t["open"] >= .5:
            g = info[db][1].get(t["name"]); el = list(g["members"]) if g else []
            out.append((t["open"], GP.typ(g) if g else "rule", el, t["name"]))
    return sorted(out, key=lambda x: -x[0])


def n_used(el, used, tabs):
    return sum((e in used) if "." in e else (e in tabs) for e in el)


def touch():
    R, F, info, ev, dbs, FE, GP = load()
    dev = [r for r in R if r["src"] == "bird dev"]
    c = collections.Counter(); per_q = collections.Counter(); nfire = []
    for r in dev:
        fs = firing(F[r["db"], r["q"]], r["db"], info, FE, GP)
        if not fs:
            continue
        used, tabs = sql_columns(ev[r["db"], r["q"]]["SQL"], dbs[r["db"]]); nfire.append(len(fs))
        ks = []
        for s, ty, el, _ in fs:
            k = min(n_used(el, used, tabs), 2); c[ty, k] += 1; c["all firing groups", k] += 1; ks.append(k)
        c["top group of the question", min(n_used(fs[0][2], used, tabs), 2)] += 1
        per_q[max(ks)] += 1
    n = len(dev); m = sum(per_q.values())
    print(f"BIRD dev: {m}/{n} flagged ({100 * m / n:.1f}%); groups firing per flagged question: median {int(np.median(nfire))}, mean {np.mean(nfire):.1f}")
    print(f"per flagged question, the firing group that the SQL uses most:  no element {per_q[0]} ({100 * per_q[0] / m:.0f}%) | one element {per_q[1]} ({100 * per_q[1] / m:.0f}%) | two or more {per_q[2]} ({100 * per_q[2] / m:.0f}%)")
    print(f"\n{'firing group type':42s} {'fires':>6s}  SQL uses: none    one   two+")
    for ty in sorted({a for a, _ in c}, key=lambda a: -sum(c[a, k] for k in range(3))):
        t = sum(c[ty, k] for k in range(3))
        print(f"{ty:42s} {t:6d}          " + "  ".join(f"{100 * c[ty, k] / t:4.0f}%" for k in range(3)))


def types():
    """Leave one group type out: flags on BIRD dev and recall on the written questions."""
    R, F, info, ev, dbs, FE, GP = load()
    dev = [r for r in R if r["src"] == "bird dev"]; w = [r for r in R if r["src"] == "written"]
    amb = [r for r in w if r["label"]]; clr = [r for r in w if not r["label"]]
    fire = {(r["db"], r["q"]): firing(F[r["db"], r["q"]], r["db"], info, FE, GP) for r in R}
    tys = sorted({x[1] for v in fire.values() for x in v})

    def rate(rs, keep):
        return sum(any(keep(x) for x in fire[r["db"], r["q"]]) for r in rs)
    print(f"{'':42s} {'BIRD dev flagged':>17s} {'written recall':>15s} {'written FA':>11s}")
    def show(name, keep):
        a, b, d = rate(dev, keep), rate(amb, keep), rate(clr, keep)
        print(f"{name:42s} {a:5d} = {100 * a / len(dev):5.1f}%   {b:3d}/{len(amb)} = {100 * b / len(amb):3.0f}%   {d:2d}/{len(clr)} = {100 * d / len(clr):3.0f}%")
    show("all groups", lambda x: True)
    print("only this type")
    for ty in tys:
        show("  " + ty, lambda x, ty=ty: x[1] == ty)
    print("without this type")
    for ty in tys:
        show("  " + ty, lambda x, ty=ty: x[1] != ty)
    print("fixed rule at a higher value")
    for th in (.6, .7, .8, .9, .95, .99):
        show(f"  score >= {th}", lambda x, th=th: x[0] >= th)
    return fire, tys, dev, amb, clr


def judged():
    R, F, info, ev, dbs, FE, GP = load()
    J = json.load(open(CACHE / "bird_flags_judged.json")); c = collections.Counter()
    for db, xs in J.items():
        for x in xs:
            if "verdict" not in x:
                continue
            fs = firing(F[db, x["q"]], db, info, FE, GP); used, tabs = sql_columns(x["sql"], dbs[db])
            k = max(min(n_used(el, used, tabs), 2) for _, _, el, _ in fs) if fs else 0
            k0 = min(n_used(fs[0][2], used, tabs), 2) if fs else 0
            v = "false alarm" if x["verdict"].startswith("not open") else "open"
            c["best", k, v] += 1; c["top", k0, v] += 1; c["type", fs[0][1] if fs else "?", v] += 1
            c["n", min(len(fs), 4), v] += 1; c["score", ">=.9" if x["score"] >= .9 else ".7-.9" if x["score"] >= .7 else ".5-.7", v] += 1
    for a, title in (("top", "elements of the top firing group used by the SQL"), ("best", "most elements of any firing group used by the SQL"),
                     ("type", "type of the top firing group"), ("n", "number of firing groups (4 = 4 or more)"), ("score", "score of the top group")):
        print(title)
        for k in sorted({k for (b, k, _) in c if b == a}, key=str):
            fa, op = c[a, k, "false alarm"], c[a, k, "open"]
            print(f"   {str(k):42s} false alarm {fa:2d} | open {op:2d} | false {100 * fa / (fa + op):3.0f}%")



VARIANTS = {"current: mean(read head, min(rel, ent))": lambda po, r, h: (po + min(r, h)) / 2,
            "both: min(read head, min(rel, ent))": lambda po, r, h: min(po, r, h),
            "read head only": lambda po, r, h: po,
            "read head and relevance": lambda po, r, h: min(po, r),
            "min(rel, ent) only": lambda po, r, h: min(r, h)}


def parts():
    """Word groups: which part of the score lets a group fire, and the fixed rule under other combinations of the same parts."""
    import unified as U, detector_eval as DE
    R, F, info, ev, dbs, FE, GP = load()

    def gs(f, db):
        f = FE.cut(f, db, BAD); out = []
        for g in f["groups"]:
            s = min(1.0, (g["s1"] + g["s3"]) / 2 / f["top"])
            out.append((g["po"], U.relevance(g), U.entropy(np.array(g["e"]), np.array(g["xm"]), U.TAU), s, g))
        return out, max([t["open"] for t in f["triggers"]], default=0.0)
    dev = [r for r in R if r["src"] == "bird dev"]; c = collections.defaultdict(list)
    for r in dev:
        used, tabs = sql_columns(ev[r["db"], r["q"]]["SQL"], dbs[r["db"]]); G, _ = gs(F[r["db"], r["q"]], r["db"])
        for po, rl, h, s, g in G:
            if (po + min(rl, h)) / 2 >= .5 and s >= .5:
                k = min(n_used(g["members"], used, tabs), 2); named = sum(e >= .5 for e in g["e"])
                c[k].append((po, rl, h, named))
    print("word groups firing on BIRD dev, by how many of their elements the reference SQL uses")
    print(f"{'':12s} {'n':>4s}  read head: mean  >=.5 |  relevance: mean  >=.5 |  entropy: mean  >=.5 |  both parts >=.5 | a member named in the question")
    for k in sorted(c):
        a = np.array(c[k]); m = np.minimum(a[:, 1], a[:, 2])
        print(f"{('none', 'one', 'two+')[k]:12s} {len(a):4d}   {a[:, 0].mean():10.2f} {100 * (a[:, 0] >= .5).mean():5.0f}% | {a[:, 1].mean():10.2f} {100 * (a[:, 1] >= .5).mean():5.0f}% |"
              f" {a[:, 2].mean():8.2f} {100 * (a[:, 2] >= .5).mean():5.0f}% | {100 * ((a[:, 0] >= .5) & (m >= .5)).mean():10.0f}%     | {100 * (a[:, 3] > 0).mean():4.0f}%")

    sets = [("BIRD dev (clear)", [(False, r["db"], F[r["db"], r["q"]]) for r in dev]),
            ("BIRD written", [(r["label"], r["db"], F[r["db"], r["q"]]) for r in R if r["src"] == "written"])]
    for s in U.SPLITS:
        if (CACHE / f"detfeats_{DE.TAG}_{s}.pkl").exists():
            sets.append((s, [(f["label"], f["db"], f) for f in DE.feats(s)]))
    print(f"\nfixed rule 0.5 under other combinations (probe filter on; rule groups unchanged)\n{'':42s} " + " ".join(f"{n[:20]:>22s}" for n, _ in sets))
    print(f"{'':42s} " + " ".join(f"{'recall / false alarms':>22s}" for _ in sets))
    for name, fn in VARIANTS.items():
        row = []
        for _, rs in sets:
            tp = fp = na = nc = 0
            for y, db, f in rs:
                G, t = gs(f, db); z = max([min(fn(po, rl, h), s) if s >= .5 else 0.0 for po, rl, h, s, _ in G] + [t]) >= .5
                na += y; nc += not y; tp += z and y; fp += z and not y
            row.append(f"{(f'{100 * tp / na:3.0f}%' if na else '  - '):>10s} / {100 * fp / max(nc, 1):4.1f}%   ")
        print(f"{name:42s} " + " ".join(f"{x:>22s}" for x in row))


if __name__ == "__main__":
    globals()[sys.argv[1]]()
