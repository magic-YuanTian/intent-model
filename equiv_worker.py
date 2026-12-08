"""One bounded equivalence check with VeriEQL (the checker inside SpotIt+, https://github.com/ai-ar-research/SpotIt-plus).

Run by group_equiv.py with the checker's own Python environment.  stdin: {"a": sql, "b": sql, "schema": {TABLE: {COLUMN: type}}, "constraints": [...], "bound": k}
stdout, last line: {"equivalent": bool, "time": seconds, "counterexample": text} or {"error": text}.
SQLite's rowid is rewritten to the table's primary key.  The schema and its primary and foreign keys come from the caller
(group_equiv.schema, read from the SQLite file); no mined constraints, no LLM.
"""
import collections, contextlib, io, json, os, re, sys

ROOT = os.environ["VERIEQL_ROOT"]
sys.path.insert(0, ROOT)


def clean(sql):
    """Identifiers as in the checker's BIRD schema files (the rule of SpotIt+'s run_rule_based.clean_up)."""
    def f(m):
        c = m.group(1).upper().replace(" ", "_")
        c = re.sub(r"(\d+)-(\d+)", r"\1_\2", c); c = re.sub(r"([A-Z]+)-(\d+)", r"\1\2", c).replace("-", "_")
        return re.sub(r"_+", "_", re.sub(r"[^A-Z0-9_]", "", c)).strip("_")
    return re.sub(r'"([^"]+)"', f, re.sub(r"`([^`]+)`", f, " ".join(sql.split()).upper()))


def rowid(sql, cons):
    """SQLite's rowid is not known to the checker: write the single-column primary key of the table that follows it."""
    pk = collections.defaultdict(list)
    for c in cons:
        for v in c.get("primary", []):
            t, col = v["value"].split("__", 1); pk[t].append(col)
    def f(m):
        t = re.search(r"\bFROM\s+([A-Z0-9_]+)", sql[m.end():]); ks = pk.get(t.group(1), []) if t else []
        if len(ks) == 1 or (ks and re.match(r"\s*(,|FROM\b)", sql[m.end():])):      # several key columns only in a plain select list
            return ", ".join(ks)
        raise ValueError("rowid of a table without a usable primary key")
    return re.sub(r"\bROWID\b", f, sql)


if __name__ == "__main__":
    j = json.load(sys.stdin)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            from verieql import verify_sql_equivalence
            from constants import DIALECT, DATE_SHIFT_PATTERN
            a, b = (rowid(clean(j[k]), j["constraints"]) for k in "ab")
            cfg = dict(generate_code=False, timer=True, show_counterexample=True, dialect=DIALECT.MYSQL, all_null_is_deleted=True)
            cfg["encode_date"] = any(k in q for q in (a, b) for k in ("STRFTIME", "JULIANDAY")) or any(re.search(DATE_SHIFT_PATTERN, q) for q in (a, b))
            cfg["encode_string"] = cfg["encode_date"] or any(k in q for q in (a, b) for k in (" LIKE ", "SUBSTR", "||"))
            r = verify_sql_equivalence(a, b, j["schema"], j["bound"], j["constraints"], **cfg)
        out = dict(equivalent=r["equivalent"], time=r["time_cost"], counterexample=(r["counterexample"] or "")[:3000])
    except BaseException as e:
        out = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
    print("\n" + json.dumps(out))
