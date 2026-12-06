"""Rebuild stability of the LLM word groups: the proposal step (groups.PROPOSE, then groups.COMPLETE) is run again
from scratch for a database and the resulting groups are compared with the stored build and with each other.
Schema-rule groups are deterministic and are not part of this test.  LLM steps through subagents (task "rebuild").

    python rebuild.py export 1 2          # round 1 (proposal) of runs 1 and 2 for the 11 BIRD databases
    python rebuild.py export 1 2          # again after the answers exist: round 2 (completion pass)
    python rebuild.py score               # agreement between builds; what the unstable groups are
"""
import collections, itertools, json, sys
import numpy as np
import offline_llm as OL
from vector_index import CACHE

TASK = "rebuild"


def dbs():
    return sorted(json.load(open(CACHE / "group_probes_bird.json")))


def export(*runs):
    import groups as G
    from base_intents import load_database
    from pipeline import schema_text
    A = OL.collect(TASK); jobs = {}
    for db in dbs():
        schema, fks = schema_text(load_database(db))
        for r in runs:
            p = A.get(f"{db}__r{r}__p")
            if p is None:
                jobs[f"{db}__r{r}__p"] = G.PROPOSE.format(db=db, schema=schema, fks=fks)
            elif f"{db}__r{r}__c" not in A:
                found = "\n".join(f"- {', '.join(map(str, g.get('members', [])))}: {', '.join(map(str, g.get('phrases', [])))}" for g in p.get("groups", [])) or "(none)"
                jobs[f"{db}__r{r}__c"] = G.COMPLETE.format(db=db, schema=schema, fks=fks, found=found)
    print(OL.export(TASK, jobs), "jobs,", sum(map(len, jobs.values())) // 4, "prompt tokens (approx.)")


def builds():
    """db -> {build name: [group]}; build "stored" is the one the pipeline uses."""
    import groups as G
    from base_intents import load_database
    A = OL.collect(TASK); out = {}
    for db in dbs():
        d = load_database(db); out[db] = {"stored": G.groups(db)}
        for r in sorted({k.split("__r")[1].split("__")[0] for k in A if k.startswith(db + "__r")}):
            p, c = A.get(f"{db}__r{r}__p"), A.get(f"{db}__r{r}__c")
            if p is not None and c is not None:
                out[db]["run " + r] = G._check(d, list(p.get("groups", [])) + list(c.get("groups", [])))
    return out


def match(g, hs):
    """Is group g reproduced in the list hs?  exact: same member set; soft: two members in common."""
    a = set(g["members"])
    return any(set(h["members"]) == a for h in hs), any(len(a & set(h["members"])) >= 2 for h in hs)


def pairs(gs):
    return {frozenset(p) for g in gs for p in itertools.combinations(sorted(set(g["members"])), 2)}


def judged():
    """(db, member set) -> judged real (blind judge, bird_validity.py) for the sampled word groups."""
    S = json.load(open(CACHE / "site_judge_bird_sites.json")); A = OL.collect("site_judge_bird"); out = {}
    for db, ss in S.items():
        for j, x in enumerate(ss):
            v = (A.get(db) or {}).get(str(j + 1))
            if v is not None and x["src"] == "word group":
                out[db, frozenset(x["members"])] = bool(v.get("real"))
    return out


def written():
    """Written ambiguous questions on BIRD: [(db, kind, elements named by the question writer, members of the matched word group or None)]."""
    import site_coverage as SC
    Q = [r for r in SC.questions("bird") if r["label"]]; M = OL.collect("cover_match_bird"); S = json.load(open(CACHE / "cover_sites_bird.json"))
    by = collections.defaultdict(list); out = []
    for r in Q:
        by[r["db"]].append(r)
    for db, rs in by.items():
        for i, r in enumerate(rs):
            s = ((M.get(db) or {}).get(str(i + 1)) or {}).get("site"); ms = None
            if isinstance(s, int) and 1 <= s <= len(S[db]) and S[db][s - 1]["type"] == "group":
                ms = [m.strip() for m in S[db][s - 1]["text"].split("elements: ")[1].split("  (words")[0].split(" | ")]
            out.append((db, r["kind"], [str(e).lower() for e in r["elements"]], ms))
    return out


def score():
    B = builds(); J = judged(); W = written(); P = json.load(open(CACHE / "group_probes_bird.json"))
    names = sorted({n for d in B.values() for n in d}); runs = [n for n in names if n != "stored"]
    print("builds:", names, "| databases:", len(B))
    print("\n1. size and pairwise agreement (groups: exact = same members, soft = two members in common; pairs = two elements in one group)")
    print(f"{'database':34s} " + " ".join(f"{n:>7s}" for n in names) + "   pair Jaccard between builds")
    jac = collections.defaultdict(list)
    for db, d in B.items():
        line = f"{db:34s} " + " ".join(f"{len(d.get(n, [])):7d}" for n in names) + "   "
        for a, b in itertools.combinations(names, 2):
            if a in d and b in d:
                pa, pb = pairs(d[a]), pairs(d[b]); j = len(pa & pb) / max(len(pa | pb), 1); jac[a, b].append(j); line += f"{a[:6]}/{b[:6]} {j:.2f}  "
        print(line)
    print("mean pair Jaccard:", {f"{a}/{b}": round(float(np.mean(v)), 2) for (a, b), v in jac.items()})
    rep = collections.Counter()
    for db, d in B.items():
        for a in names:
            for g in d.get(a, []):
                others = [d[b] for b in names if b != a and b in d]
                ex = sum(match(g, h)[0] for h in others); so = sum(match(g, h)[1] for h in others)
                rep[a, "n"] += 1; rep[a, "exact", ex] += 1; rep[a, "soft", so] += 1
    for a in names:
        n = rep[a, "n"]
        print(f"   groups of {a:7s} n {n:4d} | reproduced in both other builds: exact {100 * rep[a, 'exact', 2] / n:3.0f}% soft {100 * rep[a, 'soft', 2] / n:3.0f}% | "
              f"in one: exact {100 * rep[a, 'exact', 1] / n:3.0f}% soft {100 * rep[a, 'soft', 1] / n:3.0f}% | in none: exact {100 * rep[a, 'exact', 0] / n:3.0f}% soft {100 * rep[a, 'soft', 0] / n:3.0f}%")

    print("\n2. is a reproduced group more often valid?  (stored word groups; k = number of the new runs that reproduce it, soft)")
    c = collections.Counter(); outc = {(db, frozenset(g["members"])): g["outcome"] for db, gs in P.items() for g in gs if g["source"] != "schema rule"}
    for db, d in B.items():
        for g in d["stored"]:
            k = sum(match(g, d[r])[1] for r in runs if r in d); key = (db, frozenset(g["members"]))
            c["n", k] += 1
            if key in J:
                c["judged", k] += 1; c["real", k] += J[key]
            if key in outc:
                c["probed", k] += 1; c["differ", k] += outc[key] in ("different", "different, one empty", "partly same")
    for k in sorted({k for _, k in c}):
        print(f"   k = {k}: {c['n', k]:4d} groups | judged real {c['real', k]}/{c['judged', k]} | probes differ {c['differ', k]}/{c['probed', k]}")

    print("\n3. written ambiguous questions (Element kind): does each build have a group with two of the question's elements?")
    E = [w for w in W if w[1] == "E"]; c = collections.Counter()
    for db, _, el, ms in E:
        hit = {n: any(len(set(el) & set(g["members"])) >= 2 for g in B[db].get(n, [])) for n in names}
        for n in names:
            c[n] += hit[n]
        c["any"] += any(hit.values()); c["all"] += all(hit.values()); c["two"] += sum(hit.values()) >= 2
        c["matched by judge to a stored word group"] += ms is not None
        if ms is not None:
            c["of these, reproduced in every new run"] += all(any(len(set(ms) & set(g["members"])) >= 2 for g in B[db].get(r, [])) for r in runs)
            c["of these, reproduced in some new run"] += any(any(len(set(ms) & set(g["members"])) >= 2 for g in B[db].get(r, [])) for r in runs)
    print(f"   {len(E)} questions |", " | ".join(f"{k}: {v}" for k, v in c.items()))

    print("\n4. how many pairs do all builds miss?  (incidence estimator Chao2 over the builds, per database, summed)")
    tot = collections.Counter()
    for db, d in B.items():
        t = len(d); cnt = collections.Counter(p for n in d for p in pairs(d[n])); q1 = sum(v == 1 for v in cnt.values()); q2 = sum(v == 2 for v in cnt.values())
        est = len(cnt) + (t - 1) / t * (q1 * (q1 - 1) / (2 * (q2 + 1)))
        tot["seen"] += len(cnt); tot["est"] += est; tot["one"] += len(pairs(d["stored"])); tot["q1"] += q1; tot["q2"] += q2; tot["q3"] += sum(v >= 3 for v in cnt.values())
    print(f"   pairs seen by any build {tot['seen']} (in one build {tot['q1']}, two {tot['q2']}, three {tot['q3']}) | estimated total {tot['est']:.0f} | "
          f"one build (stored) holds {tot['one']} = {100 * tot['one'] / tot['est']:.0f}% of the estimate | all builds together {100 * tot['seen'] / tot['est']:.0f}%")


def clusters(d):
    """Groups of all builds of one database linked when they share two members (connected components) -> [set of build names]."""
    items = [(n, frozenset(g["members"])) for n in d for g in d[n]]; par = list(range(len(items)))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for i in range(len(items)):
        for j in range(i):
            if len(items[i][1] & items[j][1]) >= 2:
                par[find(i)] = find(j)
    out = collections.defaultdict(set)
    for i, (n, _) in enumerate(items):
        out[find(i)].add(n)
    return list(out.values())


def more():
    B = builds(); J = judged(); names = sorted({n for d in B.values() for n in d}); runs = [n for n in names if n != "stored"]
    el = lambda gs: {m for g in gs for m in g["members"]}
    jac = [len(el(d[a]) & el(d[b])) / max(len(el(d[a]) | el(d[b])), 1) for d in B.values() for a, b in itertools.combinations(names, 2)]
    print(f"elements that are in some group: mean Jaccard between two builds {np.mean(jac):.2f}")
    c = collections.Counter(); t = len(names)
    for db, d in B.items():
        for cl in clusters(d):
            c[len(cl)] += 1; c["stored"] += "stored" in cl
    q1, q2 = c[1], c[2]; seen = c[1] + c[2] + c[3]; est = seen + (t - 1) / t * q1 * (q1 - 1) / (2 * (q2 + 1))
    print(f"decisions (groups of all builds linked by two shared members): {seen} | in one build {c[1]}, two {c[2]}, three {c[3]} | "
          f"estimated total (Chao2) {est:.0f} | the stored build has {c['stored']} = {100 * c['stored'] / est:.0f}% | three builds together {100 * seen / est:.0f}%")
    c = collections.Counter()
    for db, d in B.items():
        for g in d["stored"]:
            key = (db, frozenset(g["members"]))
            if key in J:
                k = sum(match(g, d[r])[0] for r in runs if r in d); c["n", k] += 1; c["real", k] += J[key]
    print("stored groups judged blind, by the number of new runs with exactly the same members:", {k: f"{c['real', k]}/{c['n', k]} real" for k in (0, 1, 2)})
    sz = collections.defaultdict(list)
    for db, d in B.items():
        for g in d["stored"]:
            sz[sum(match(g, d[r])[0] for r in runs if r in d)].append(len(g["members"]))
    print("mean number of members of a stored group, by exact reproductions:", {k: round(float(np.mean(v)), 1) for k, v in sorted(sz.items())})


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
