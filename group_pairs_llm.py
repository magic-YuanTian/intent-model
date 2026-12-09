"""More training questions for word groups, written offline by an LLM (subagents, offline-llm skill).

For a word group of a training database (several columns or tables that one everyday word can mean) the read head must
tell three things apart.  The existing rows (group_read.data) are real Spider questions and one rewrite each; the forms
below are the ones the detector gets wrong on unseen databases (2026-12-08: of 373 ambiguous AMBROSIA "vague" questions
the right group exists for 94%, but 13% are read as not open, and 111 clear questions that name a member are read as open):
    open     the question uses an everyday word and does not say which member is meant            -> 2 (open)
    named    the question says which member, in its own words (one question per member)            -> 1 (named)
    both     the question asks for every member explicitly ("the city and the country")            -> 1 (named)
Each new question is also paired with another group of the same database                           -> 0 (none)

    python group_pairs_llm.py export [n databases=40] [groups per database=8]   # task group_pairs1
    python group_pairs_llm.py ingest                                            # -> .cache/group_pairs1.json  [question, group text, label]
    python group_pairs_llm.py export_weak / ingest_weak                         # task group_pairs2 -> .cache/group_pairs2.json

Weak groups (second task).  Offline every group has a strength (how readily one word means either member); the detector
drops groups below 0.5 with a fixed gate, and the read head has never seen a weak group with a question that uses its
word.  Here every training database gets, per weak group (at most 12), 2 questions that use the group's word: label 1 (not open), so that
the model itself can learn which groups a word does not leave open (members that are parts of one thing, or different things).
Groups are the strong groups of the training databases that already carry rewrites (real_rewrites_strong.pkl).
"""
import ast, collections, json, pickle, random, sys
import offline_llm as OL
from base_intents import load_database
from vector_index import CACHE

TASK, OUT = "group_pairs1", CACHE / "group_pairs1.json"
PROMPT = """You write questions that a user could ask about a database, for training an ambiguity detector.

Database "{db}". Tables involved (columns with a few stored values):
{schema}

Below are {n} groups. Each group lists MEMBERS (columns or tables) that one everyday word or phrase can refer to.
For every group write natural, varied questions, as different users would phrase them (wh-questions, requests, short
commands; with or without filters, counts, ordering). Do not copy column names with underscores into a question.

  "open":  2 questions that use an everyday word or phrase which fits ALL members equally well, and that do not say
           which member is meant. A reader who knows the schema could not tell which member to use.
  "named": one question per member, in the same order as the members. It must make clear that THIS member is meant
           and not the others, in natural words (not necessarily the column name).
  "both":  1 question that explicitly asks for all members at once (for example "the city and the country").

Groups:
{groups}

Answer with one JSON object and nothing else, keyed by group number:
{{"1": {{"open": ["...", "..."], "named": ["...", "..."], "both": ["..."]}}, "2": {{...}}}}
If no sensible "open" question exists for a group, give "open": [] for it."""


def groups():
    """{db: [dict(members, kind, phrase)]} for the strong groups with rewrites, most rewrites first."""
    rw = pickle.load(open(CACHE / "real_rewrites_strong.pkl", "rb")); n = collections.Counter(); G = {}
    for x in rw.values():
        ms = x["members"] if isinstance(x["members"], list) else ast.literal_eval(x["members"])
        k = (x["db"], tuple(ms)); n[k] += 1; G[k] = dict(members=list(ms), kind=x["kind"], phrase=x["phrase"])
    out = collections.defaultdict(list)
    for k, _ in n.most_common():
        out[k[0]].append(G[k])
    return out


def weak(db, limit=12):
    """Groups of the offline space whose strength (as in detector.Detector, without the first-pass score) is below half of
    the database's scale, most clearly weak first: dict(members, kind, phrase, rel)."""
    V = json.load(open(CACHE / f"groups_verify3_{db}.json")); raw = {k: (0.5 + v["duplicates"] + v["alternatives"]) / 2 for k, v in V.items()}
    top = max(sum(sorted(raw.values(), reverse=True)[:3]) / max(min(len(raw), 3), 1), 0.05)
    ks = sorted((k for k in raw if raw[k] / top < 0.5 and V[k].get("word")), key=lambda k: raw[k])[:limit]
    return [dict(members=k.split("|"), kind="columns" if "." in k else "tables", phrase=V[k]["word"], rel=V[k]) for k in ks]


PROMPT_W = """You write questions that a user could ask about a database, for training an ambiguity detector.

Database "{db}". Tables involved (columns with a few stored values):
{schema}

Below are {n} groups of columns or tables, each with an everyday WORD that relates to its members.
For every group write 2 natural, different questions that use that word (or a close everyday phrase for it) the way a
real user would: wh-questions, requests or short commands, with or without filters, counts or ordering.
Do not copy column names with underscores into a question and do not name the members explicitly.

Groups:
{groups}

Answer with one JSON object and nothing else, keyed by group number:
{{"1": ["...", "..."], "2": ["...", "..."]}}"""


def jobs_weak(n_db=101):
    G = groups(); dbs = sorted(G); random.Random(0).shuffle(dbs); out = {}
    for db in dbs[:n_db]:
        gs = weak(db)
        if gs:
            txt = "\n".join(f"{i + 1}. MEMBERS: {' | '.join(g['members'])}   WORD: {g['phrase']}" for i, g in enumerate(gs))
            out[db] = (PROMPT_W.format(db=db, schema=schema(db, gs), n=len(gs), groups=txt), gs)
    return out


def export_weak():
    J = jobs_weak(); print(OL.export("group_pairs2", {k: p for k, (p, _) in J.items()}), "jobs written;", sum(len(g) for _, g in J.values()), "weak groups")


def ingest_weak():
    import group_read as RD
    J = jobs_weak(); A = OL.collect("group_pairs2"); rng = random.Random(0); rows = []
    for db, (_, gs) in J.items():
        a = A.get(db) or {}
        for i, g in enumerate(gs):
            for q in (a.get(str(i + 1)) or [])[:2]:
                if isinstance(q, str) and 12 <= len(q) <= 300 and "_" not in q:
                    rows.append([q, RD.gtext(g["members"], g["kind"], g["phrase"], rng), 1])
    json.dump(rows, open(CACHE / "group_pairs2.json", "w")); print(len(rows), "rows -> group_pairs2.json")


def schema(db, gs):
    D = load_database(db); tabs = sorted({m.split(".")[0] for g in gs for m in g["members"]}); lines = []
    for t in tabs:
        cols = [c for c in D.columns.values() if c.table == t]
        lines.append(f"  {t}: " + "; ".join(c.name + (" (" + ", ".join(str(v)[:24] for v in list(getattr(c, 'values', None) or [])[:3]) + ")" if getattr(c, "values", None) else "") for c in cols[:14]))
    return "\n".join(lines)


def jobs(n_db=40, per=8):
    G = groups(); dbs = sorted(G); random.Random(0).shuffle(dbs); out = {}
    for db in dbs[:n_db]:
        gs = G[db][:per]
        txt = "\n".join(f"{i + 1}. MEMBERS: {' | '.join(g['members'])}   (words people use: {g['phrase']})" for i, g in enumerate(gs))
        out[db] = (PROMPT.format(db=db, schema=schema(db, gs), n=len(gs), groups=txt), gs)
    return out


def export(n_db="40", per="8"):
    J = jobs(int(n_db), int(per)); print(OL.export(TASK, {k: p for k, (p, _) in J.items()}), "jobs written;", sum(len(g) for _, g in J.values()), "groups")


def ingest(n_db="40", per="8"):
    import group_read as RD
    J = jobs(int(n_db), int(per)); A = OL.collect(TASK); rng = random.Random(0); rows = []; c = collections.Counter()
    ok = lambda q: isinstance(q, str) and 12 <= len(q) <= 300 and "_" not in q
    for db, (_, gs) in J.items():
        a = A.get(db) or {}; new = []
        for i, g in enumerate(gs):
            x = a.get(str(i + 1))
            if not isinstance(x, dict):
                c["group without answer"] += 1; continue
            named = x.get("named") if isinstance(x.get("named"), list) and len(x["named"]) == len(g["members"]) else []
            qs = [(q, 2) for q in (x.get("open") or [])[:2]] + [(q, 1) for q in named] + [(q, 1) for q in (x.get("both") or [])[:1]]
            for q, y in qs:
                if ok(q):
                    new.append((q, i, y)); c[("open", "named")[y == 1] if y else "none"] += 1
        for q, i, y in new:                                   # the group text as at training time (words shown half of the time)
            g = gs[i]; rows.append([q, RD.gtext(g["members"], g["kind"], g["phrase"], rng), y])
            other = [h for j, h in enumerate(gs) if j != i and not ({m.split(".")[0] for m in h["members"]} & {m.split(".")[0] for m in g["members"]})]
            if other:
                h = rng.choice(other); rows.append([q, RD.gtext(h["members"], h["kind"], h["phrase"], rng), 0]); c["none (other group)"] += 1
    json.dump(rows, open(OUT, "w")); print(len(rows), "rows ->", OUT, dict(c))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
