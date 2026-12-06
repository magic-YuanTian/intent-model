"""Reasoning over the intent graph at query time, without an LLM and without the encoder (symbolic steps on top of its scores).

Step "region": which part of the schema is the question about?
    link     a table or column is LINKED when the question contains its name, or a stored value of the column (strings only)
    region   the linked tables, the tables of linked columns, and the tables on a shortest key path between two of them
    rule     a decision can only be open for this question if one of its elements lies in the region

    JOINT_TAG=<tag> python onto_reason.py region      # BIRD: flag rate, recall and false alarms with and without the rule
"""
import collections, itertools, json, pickle, re, sys
import numpy as np
import ambiguity_score as AS

FE, D, DE = AS.FE, AS.D, AS.DE
STOP = {"id", "name", "the", "of", "a", "no", "num", "type", "code", "date", "is", "in", "and", "or", "to", "for", "by"}
stem = lambda w: w[:-3] + "y" if w.endswith("ies") and len(w) > 4 else w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w
words = lambda s: [stem(w) for w in re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower().replace("_", " ").split() if w.isalnum() or True]
norm = lambda s: [stem(w) for w in re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", s).lower())]


class Schema:
    def __init__(self, db):
        self.db = db; self.tabs = list(db.tables); self.adj = collections.defaultdict(set)
        import triggers as TR
        for a, b in TR._fk_pairs(db):                              # declared keys, and undeclared ones the names confirm
            ta, tb = db.columns[a].table, db.columns[b].table
            self.adj[ta].add(tb); self.adj[tb].add(ta)
        self.tw = {t: [w for w in norm(t) if w not in STOP] for t in self.tabs}
        self.cw = {k: [w for w in norm(c.name) if w not in STOP] for k, c in db.columns.items()}
        self.vals = {}
        for k, c in db.columns.items():
            vs = {" ".join(re.findall(r"[a-z0-9]+", str(v).lower())) for v in (c.values or [])}
            self.vals[k] = {v for v in vs if len(v) >= 3 and not v.replace(" ", "").isdigit()}

    def path(self, a, b):
        prev = {a: None}; q = [a]
        while q:
            x = q.pop(0)
            if x == b:
                out = []
                while x is not None:
                    out.append(x); x = prev[x]
                return out
            for y in self.adj[x]:
                if y not in prev:
                    prev[y] = x; q.append(y)
        return [a, b]

    def link(self, q):
        """(linked columns by name, linked columns by value, linked tables by name)"""
        ws = set(norm(q)); ql = " " + " ".join(re.findall(r"[a-z0-9]+", q.lower())) + " "
        byname = {k for k, w in self.cw.items() if w and all(x in ws for x in w)}
        byval = {k for k, vs in self.vals.items() if any(f" {v} " in ql for v in vs)}
        tabs = {t for t, w in self.tw.items() if w and all(x in ws for x in w)}
        return byname, byval, tabs

    def region(self, q, names=True):
        byname, byval, tabs = self.link(q)
        T = set(tabs) | {self.db.columns[k].table for k in byval} | ({self.db.columns[k].table for k in byname} if names else set())
        for a, b in itertools.combinations(sorted(T), 2):
            T |= set(self.path(a, b))
        return T

    def tables_of(self, elements):
        return {self.db.columns[e].table if e in self.db.columns else e for e in elements if e in self.db.columns or e in self.db.tables}


def region():
    import bird_eval as BE, triggers as TR
    from base_intents import load_database
    tag = DE.TAG; Fb = pickle.load(open(FE.CACHE / (f"bird_feats_{tag}.pkl" if tag != "G10" else "bird_feats.pkl"), "rb"))
    P = json.load(open(FE.CACHE / "group_probes_bird.json"))
    FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()})
    R = BE.rows(); S, EL = {}, {}
    for db in {r["db"] for r in R}:
        d = load_database(db); S[db] = Schema(d); EL[db] = {t["name"]: t["elements"] for t in TR.triggers(d)}
    gold = {("bird__" + x["db_id"], x["question"]): x["SQL"].lower() for x in json.load(open(BE.DEV))}

    def flag(r, mode):
        s = S[r["db"]]; f = FE.cut(Fb[r["db"], r["q"]], r["db"], ("same",)); cs = AS.components(f, 0.5)
        if mode == "none" or not cs:
            return bool(cs)
        if mode == "oracle":
            toks = set(re.findall(r"[a-z_][a-z0-9_]*", gold.get((r["db"], r["q"]), ""))); T = {t for t in s.tabs if t.lower() in toks}
        else:
            T = s.region(r["q"], names=mode != "values and table names")
            if not T and mode.endswith("(keep when nothing is linked)"):
                return True
        mode0 = mode.split(" (")[0]
        for c in cs:
            et = s.tables_of(c["readings"] if c["source"] == "word group" else EL[r["db"]].get(c["name"], []))
            if not et or (et & T if mode0 != "all elements" else et <= T):
                return True
        return False

    dev = [r for r in R if r["src"] == "bird dev"]; amb = [r for r in R if r["src"] == "written" and r["label"]]; clr = [r for r in R if r["src"] == "written" and not r["label"]]
    emp = np.mean([not S[r["db"]].region(r["q"]) for r in dev]); sz = np.mean([len(S[r["db"]].region(r["q"])) for r in dev]); nt = np.mean([len(S[r["db"]].tabs) for r in dev])
    print(f"checkpoint {tag} | BIRD dev: region is {sz:.1f} of {nt:.1f} tables on average, empty for {100 * emp:.1f}% of the questions")
    print(f"{'a decision counts when':62s} {'BIRD dev flagged':>17s} {'written recall':>15s} {'written FA':>11s}")
    for mode in ("none", "region", "region (keep when nothing is linked)", "values and table names", "all elements", "oracle"):
        name = {"none": "always (encoder only)", "region": "an element is in the region", "all elements": "all its elements are in the region",
                "values and table names": "an element is in the region (no column names)", "oracle": "an element's table is in the gold SQL (upper bound, dev only)"}.get(mode, "an element is in the region, or nothing is linked")
        w = (f"{sum(flag(r, mode) for r in amb):9d}/{len(amb)} {sum(flag(r, mode) for r in clr):8d}/{len(clr)}") if mode != "oracle" else ""
        print(f"{name:62s} {100 * np.mean([flag(r, mode) for r in dev]):16.1f}% {w}")



def rules():
    """Steps added one at a time on BIRD.  named: a word group is settled when the question names some but not all of its members
    (name or stored value; the evidence g["e"] the detector already computes).  hint: the same test on the hint text that BIRD
    gives with each dev question (context supplied with the question; the written questions have none)."""
    import bird_eval as BE, curve as C, triggers as TR
    from base_intents import load_database
    tag = DE.TAG; Fb = pickle.load(open(FE.CACHE / (f"bird_feats_{tag}.pkl" if tag != "G10" else "bird_feats.pkl"), "rb"))
    P = json.load(open(FE.CACHE / "group_probes_bird.json"))
    FE.OUT.update({db: ({tuple(g["members"]): g["outcome"] for g in gs if g["source"] != "schema rule"}, {g["name"]: g["outcome"] for g in gs if g["source"] == "schema rule"}) for db, gs in P.items()})
    R = BE.rows(); S, EL = {}, {}
    for db in {r["db"] for r in R}:
        d = load_database(db); S[db] = Schema(d); EL[db] = {t["name"]: t["elements"] for t in TR.triggers(d)}
    hint = {("bird__" + x["db_id"], x["question"]): x.get("evidence") or "" for x in json.load(open(BE.DEV))}

    def flag(r, steps):
        s = S[r["db"]]; f = FE.cut(Fb[r["db"], r["q"]], r["db"], ("same",)); T = s.region(r["q"]) if "region" in steps else None
        hn, hv, _ = s.link(hint.get((r["db"], r["q"]), "")) if "hint" in steps else (set(), set(), set())
        for g, sc in zip(f["groups"], C.all_groups(f)):
            if min(sc["open"], sc["strength"]) < .5:
                continue
            e = np.array(g["e"]) >= .5; h = np.array([m in hn or m in hv for m in g["members"]])
            if ("named" in steps and e.any() and not e.all()) or ("hint" in steps and h.any() and not h.all()):
                continue
            if T is not None and T and not (s.tables_of(g["members"]) & T):
                continue
            return True
        for t in f["triggers"]:
            et = s.tables_of(EL[r["db"]].get(t["name"], []))
            if t["open"] >= .5 and not (T and et and not (et & T)):
                return True
        return False

    dev = [r for r in R if r["src"] == "bird dev"]; amb = [r for r in R if r["src"] == "written" and r["label"]]; clr = [r for r in R if r["src"] == "written" and not r["label"]]
    print(f"checkpoint {tag}\n{'steps on top of the encoder':40s} {'BIRD dev flagged':>17s} {'written recall':>15s} {'written FA':>11s} {'F1 written':>11s}")
    for steps in ((), ("named",), ("named", "hint"), ("region",), ("named", "region"), ("named", "hint", "region")):
        tp = sum(flag(r, steps) for r in amb); fp = sum(flag(r, steps) for r in clr)
        print(f"{' + '.join(steps) or 'none':40s} {100 * np.mean([flag(r, steps) for r in dev]):16.1f}% {tp:9d}/{len(amb)} {fp:8d}/{len(clr)} {2 * tp / (tp + fp + len(amb)):11.3f}")


_PROBES = {}


def probes_of(db):
    """{decision key: set of probe queries}; key = tuple of members for a word group, name for a rule group."""
    if not _PROBES:
        for f in ("group_probes.json", "group_probes_bird.json", "group_probes_bird_gaps.json"):
            for d, gs in json.load(open(FE.CACHE / f)).items():
                for g in gs:
                    _PROBES.setdefault(d, {})[g["name"] if g["source"] == "schema rule" else " | ".join(g["members"])] = set(g.get("probes") or [])
    return _PROBES.get(db, {})


def merged(cs, db):
    """Components that are the same decision (they share two probe queries: graph edge same_probes) become one; p is the largest."""
    pr = probes_of(db); out = []
    for c in sorted(cs, key=lambda c: -c["p"]):
        q = pr.get(c["name"], set())
        for o in out:
            if len(q & o["_probes"]) >= 2:
                o["also"].append(c["name"]); break
        else:
            out.append(dict(c, _probes=set(q), also=[]))
    tot = sum(o["p"] for o in out)
    return [dict({k: v for k, v in o.items() if k != "_probes"}, share=o["p"] / tot) for o in out]


def duplicates():
    """How many open decisions does a question have before and after merging duplicates?"""
    S = AS.sets(); print(f"checkpoint {DE.TAG}\n{'':18s} open decisions per ambiguous question (p >= .5): listed, after merging | per clear question: listed, after merging")
    for name, rows in S.items():
        a = [[c for c in AS.components(f) if c["p"] >= .5] for y, f, _ in rows]; m = [merged(c, f["db"]) for c, (y, f, _) in zip(a, rows)]
        y = np.array([r[0] for r in rows]); la = np.array(list(map(len, a))); lm = np.array(list(map(len, m)))
        print(f"{name:18s} {la[y].mean():6.2f} {lm[y].mean():6.2f} | {la[~y].mean():6.2f} {lm[~y].mean():6.2f}")


def bound(cs, sch, q, EL):
    """One construction in the question is one decision.  Rule groups with the same readings are the same kind of decision
    instantiated on different elements; among those that fire, keep the ones whose elements the question links best
    (column by name or stored value, table by name) and fold the others into them."""
    byname, byval, tabs = sch.link(q); linked = byname | byval | tabs; out = []; fam = collections.defaultdict(list)
    for c in cs:
        if c["source"] == "rule":
            fam["attachment" if c["name"].startswith(("kinds of", "condition on")) else tuple(c["readings"])].append(c)   # one sub-tree of the taxonomy
        else:
            out.append(dict(c, also=[]))
    for group in fam.values():
        n = [2 * len(set(EL.get(c["name"], [])) & byval) + len(set(EL.get(c["name"], [])) & linked) for c in group]; best = max(n)   # a stored value is the stronger link
        keep = [c for c, k in zip(group, n) if k == best]; drop = [c["name"] for c, k in zip(group, n) if k < best]
        out += [dict(c, also=drop if i == 0 else []) for i, c in enumerate(keep)]
    out.sort(key=lambda c: -c["p"]); tot = sum(c["p"] for c in out) or 1
    return [dict(c, share=c["p"] / tot) for c in out]


def binding():
    """AMBROSIA scope and attachment (gold queries known): does the explanation name the right elements?
    A listed decision is RIGHT when every column it is instantiated on occurs in the gold queries (tables: at least one)."""
    import triggers as TR
    from base_intents import load_database
    A = AS.A; F = AS.PC.test_feats(); S, EL = {}, {}; res = collections.defaultdict(lambda: collections.Counter())
    for r in A.test_rows(types=("scope", "attachment"), split="test"):
        if not r["label"] or (r["db"], r["question"]) not in F:
            continue
        db = r["db"]
        if db not in S:
            d = load_database(db); S[db] = Schema(d); EL[db] = {t["name"]: t["elements"] for t in TR.triggers(d)}
        sch = S[db]; sql = r["gold_queries"].lower(); toks = set(re.findall(r"[a-z_][a-z0-9_]*", sql))
        def right(c):
            els = EL[db].get(c["name"], []) if c["source"] == "rule" else c["readings"]
            cols = [e for e in els if e in sch.db.columns]; tb = [e for e in els if e in sch.db.tables]
            return bool(els) and all(sch.db.columns[e].name.lower() in toks and sch.db.columns[e].table.lower() in toks for e in cols) and (not tb or any(t.lower() in toks for t in tb))
        cs = [c for c in AS.components(F[db, r["question"]]) if c["p"] >= .5]
        for how, lst in (("encoder only", cs), ("+ one construction, one decision", bound(cs, sch, r["question"], EL[db]))):
            k = res[r["ambig_type"], how]; k["q"] += 1; k["flagged"] += bool(lst); k["listed"] += len(lst); k["right"] += sum(map(right, lst))
            k["top right"] += bool(lst) and right(lst[0]); k["any right"] += any(map(right, lst)); k["all right"] += bool(lst) and all(map(right, lst))
    print(f"checkpoint {DE.TAG}\n{'':46s} {'flagged':>8s} {'decisions listed':>17s} {'of them right':>14s} {'first is right':>15s} {'some right':>11s} {'all right':>10s}   (shares of flagged questions)")
    for (t, how), k in sorted(res.items()):
        f = max(k["flagged"], 1)
        print(f"{t:11s} {how:34s} {k['flagged']:4d}/{k['q']:3d} {k['listed'] / f:17.2f} {100 * k['right'] / max(k['listed'], 1):13.0f}% {100 * k['top right'] / f:14.0f}% {100 * k['any right'] / f:10.0f}% {100 * k['all right'] / f:9.0f}%")


_S = {}


def schema(db):
    if db not in _S:
        import triggers as TR
        from base_intents import load_database
        d = load_database(db); _S[db] = (Schema(d), {t["name"]: t["elements"] for t in TR.triggers(d)})
    return _S[db]


def reason(f, steps=("named", "ends")):
    """The features of one question after the symbolic steps (groups and rule groups that the steps settle are removed).
    named   a word group is settled when the question names some but not all of its members (name or stored value)
    ends    counting across a relation (rule groups "A - B": rows or distinct) needs both ends in the question: each table
            element of the decision is linked by its name, by one of its column names or by a stored value"""
    sch, EL = schema(f["db"]); gs, ts = f["groups"], f["triggers"]
    if "named" in steps:
        gs = [g for g in gs if not (0 < sum(e >= .5 for e in g["e"]) < len(g["e"]))]
    if "ends" in steps and any(t["open"] >= .5 and " - " in t["name"] for t in ts):
        byname, byval, tabs = sch.link(f["q"]); T = set(tabs) | {sch.db.columns[k].table for k in byname | byval}
        ok = lambda t: " - " not in t["name"] or sch.tables_of(EL.get(t["name"], [])) <= T
        ts = [t if ok(t) else dict(t, open=0.0) for t in ts]
    return dict(f, groups=gs, triggers=ts)


def explain(f, floor=AS.FLOOR):
    """The default explanation of one question: its decisions with p >= floor after the binding step (one construction in the
    question is one decision).  The score and the flag are unchanged: binding only folds rule groups of one family into the
    best-linked one, whose name then stands for the others (listed under "also")."""
    sch, EL = schema(f["db"])
    return bound(AS.components(f, floor), sch, f["q"], EL)


def show(split="AMBROSIA test", n="6"):
    """Worked examples: score, then the listed decisions with their share, before and after binding."""
    rows = AS.sets()[split]; rng = np.random.RandomState(0); k = 0
    for i in rng.permutation(len(rows)):
        y, f, _ = rows[i]; raw = AS.components(f); cs = explain(f)
        if len(cs) == len(raw) and k % 2:
            continue                                                           # show some where binding changes the list
        k += 1
        print(f"\n[{'ambiguous' if y else 'clear'}] {f['q']}\n   score {AS.score(f):.2f}   decisions listed {len(raw)} -> {len(cs)}")
        for c in cs[:5]:
            print(f"   {c['p']:.2f}  {100 * c['share']:3.0f}%  {c['kind']} {c['name'][:60]} :: {' / '.join(map(str, c['readings']))[:100]}" + (f"   (stands for {len(c['also'])} more)" if c["also"] else ""))
        if k >= int(n):
            break


def allsets():
    """Every data set, encoder only against the symbolic steps (question-level flag at 0.5)."""
    S = AS.sets(); PCs = AS.PC.stats
    for b in AS.DE.feats("ambiqt-dev"), :
        S["ambiqt-dev"] = [(bool(x["label"]), x, None) for x in b]
    print(f"checkpoint {DE.TAG}   P / R / F1 / clear questions flagged")
    for steps in ((), ("named",), ("ends",), ("named", "ends")):
        print(" + ".join(steps) or "encoder only")
        for name, rows in S.items():
            st = PCs([("", y, D.score(reason(f, steps), True)) for y, f, _ in rows])
            print(f"   {name:18s} {st['P']:.3f} {st['R']:.3f} {st['F1']:.3f} {st['FPR']:.3f}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
