"""Probe queries written by an LLM for the exclusive groups an LLM proposed (those no schema rule has a proposer for).
The same test as every other group then admits them: run the members and compare (group_probes.judge).

    python group_llm_probes.py export fresh 2,3     # one job per database: task group_llm_probes_<tag>
    python group_llm_probes.py score  fresh 2,3     # outcome of the probe test against the blind judge
"""
import collections, json, sqlite3, sys
import group_probes as GP, offline_llm as OL
from base_intents import load_database
from vector_index import CACHE

PROMPT = """A text-to-SQL system keeps, for one database, a list of places where a question can be read in several ways.
Each candidate below names the wording, the schema items involved and the competing readings.

For each candidate write PROBE QUERIES: first one natural question that has this ambiguity, then one SQLite query per
reading that answers that question under that reading.
Rules:
- The queries of one candidate must be the same query except for the part the readings disagree on.
- Use constants that occur in the sample values of the schema, so the queries return rows.
- One query per reading, in the order the readings are listed.
- If the readings cannot be written as different queries over this schema, answer {{"cannot": "<short reason>"}} for it.

{schema}

Candidates:
{items}

Answer with JSON only, keyed by the candidate number:
{{"1": {{"question": "...", "probes": ["SELECT ...", "SELECT ..."]}}, "2": {{"cannot": "..."}}}}"""


def _new(tag, run):
    return json.load(open(CACHE / f"site_open_{tag}_r{run}.json")), {v: k for k, v in json.load(open(CACHE / f"site_propose_{tag}_ids.json")).items()}


def export(tag, run):
    from pipeline import schema_text
    N, ids = _new(tag, run)
    jobs = {ids[name]: PROMPT.format(schema=schema_text(load_database(name))[0], items="\n".join(f"{j + 1}. {s['text']}" for j, s in enumerate(new)))
            for name, new in N.items() if new}
    print(OL.export(f"group_llm_probes_{tag}", jobs), "jobs,", sum(len(v) for v in N.values()), "groups;", "\n".join(OL.bundle(f"group_llm_probes_{tag}", 6)))


def score(tag, run):
    N, ids = _new(tag, run); A = OL.collect(f"group_llm_probes_{tag}")
    pool = json.load(open(CACHE / f"site_judge_open_{tag}_r{run}.json")); J = OL.collect(f"site_judge_open_{tag}_r{run}")
    real = {(name, s["text"]): bool(((J.get(ids[name]) or {}).get(str(j + 1)) or {}).get("real")) for name, ss in pool.items() for j, s in enumerate(ss) if s["src"] == "new"}
    c = collections.Counter(); rows = []
    for name, new in N.items():
        db = load_database(name); con = sqlite3.connect(f"file:{db.path}?mode=ro", uri=True); a = A.get(ids[name]) or {}
        for j, s in enumerate(new):
            v = a.get(str(j + 1)) or {}; p = v.get("probes") or []
            if len(p) < 2:
                o = "no probes"
            else:
                try:
                    o = GP.judge([GP.run_probe(con, x.rstrip("; \n")) for x in p])
                except sqlite3.Error as e:
                    o = "sql error"
            r = real.get((name, s["text"]))
            c[o, r] += 1; rows.append(dict(db=name, group=s["text"], typ=s.get("typ"), outcome=o, judged_real=r, question=v.get("question"), probes=p, cannot=v.get("cannot")))
        con.close()
    json.dump(rows, open(CACHE / f"group_llm_probes_{tag}.json", "w"), indent=1)
    print(f"{'outcome':24s} judged real  judged not real  not judged")
    for o in sorted({o for o, _ in c}):
        print(f"{o:24s} {c[o, True]:11d} {c[o, False]:16d} {c[o, None]:11d}")
    return rows


if __name__ == "__main__":
    {"export": export, "score": score}[sys.argv[1]](sys.argv[2], sys.argv[3])
