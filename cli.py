"""One entry point for using the detector on any SQLite database.

    python cli.py download                         # fetch the trained model from huggingface.co/DoctorChaos/intent-model
    python cli.py add shop.sqlite                  # register a database under the name "shop"
    python cli.py build shop                       # offline, once per database: rule groups + word groups (LLM)
    python cli.py build shop --llm none            # rule groups only, no LLM and no API key
    python cli.py ask shop "Which stores sell each product?"
    python cli.py serve --port 8000                # POST /detect {"db": "shop", "question": "..."}

`build` uses the Anthropic API for the word groups (ANTHROPIC_API_KEY; model with --model, default claude-opus-5-5).
`ask` and `serve` use no LLM: one encoder reads the question against every group of the database.
"""
import argparse, json, os, pathlib, re, shutil, sqlite3, sys

ROOT = pathlib.Path(__file__).resolve().parent
os.environ.setdefault("JOINT_TAG", "EU")                              # the released checkpoint .cache/joint_EU10.pt (its role layer is not used)
os.environ.setdefault("JOINT_MODEL", "microsoft/deberta-v3-large")
CKPT = ROOT / ".cache" / f"joint_{os.environ['JOINT_TAG']}10.pt"
USER = ROOT / "data" / "user_dbs"


def download(args):
    """The checkpoint from the Hugging Face Hub into .cache/."""
    from huggingface_hub import hf_hub_download
    repo = args.repo or os.environ.get("INTENT_HF_REPO", "DoctorChaos/intent-model")
    if not repo:
        sys.exit("give the model repository: --repo <user>/<name> or INTENT_HF_REPO")
    CKPT.parent.mkdir(exist_ok=True)
    p = hf_hub_download(repo, CKPT.name, local_dir=str(CKPT.parent))
    print("model at", p)


def add(args):
    """Register a SQLite file: copy it and write its schema (tables, columns, types, foreign keys) in the format the code reads."""
    src = pathlib.Path(args.sqlite).resolve()
    name = args.name or re.sub(r"[^a-z0-9_]+", "_", src.stem.lower()).strip("_")
    con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY rowid")]
    if not tables:
        sys.exit(f"no tables found in {src}")
    cols, types, pks, pos = [[-1, "*"]], ["text"], [], {}
    for ti, t in enumerate(tables):
        for _, cname, ctype, _, _, pk in con.execute(f'PRAGMA table_info("{t}")'):
            pos[(t.lower(), cname.lower())] = len(cols)
            if pk:
                pks.append(len(cols))
            ct = (ctype or "text").lower()
            types.append("number" if any(k in ct for k in ("int", "real", "num", "float", "double", "dec")) else "time" if any(k in ct for k in ("date", "time")) else "boolean" if "bool" in ct else "text")
            cols.append([ti, cname])
    fks = []
    for t in tables:
        for row in con.execute(f'PRAGMA foreign_key_list("{t}")'):
            ref, frm, to = row[2], row[3], row[4]
            if to is None:                                               # "REFERENCES other" without a column: its primary key
                pk = [c[1] for c in con.execute(f'PRAGMA table_info("{ref}")') if c[5]]
                to = pk[0] if pk else None
            a, b = pos.get((t.lower(), str(frm).lower())), pos.get((str(ref).lower(), str(to).lower()))
            if a and b:
                fks.append([a, b])
    con.close()
    meta = dict(db_id=name, table_names_original=tables, table_names=[t.replace("_", " ").lower() for t in tables],
                column_names_original=cols, column_names=[[ti, c.replace("_", " ").lower()] for ti, c in cols],
                column_types=types, primary_keys=pks, foreign_keys=fks)
    USER.mkdir(parents=True, exist_ok=True)
    tj = USER / "tables.json"
    allm = [m for m in (json.load(open(tj)) if tj.exists() else []) if m["db_id"] != name] + [meta]
    json.dump(allm, open(tj, "w"), indent=1)
    dst = USER / "database" / name
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst / f"{name}.sqlite")
    print(f"added {name}: {len(tables)} tables, {len(cols) - 1} columns, {len(fks)} foreign keys")


def answer_jobs(model: str) -> int:
    """Answer every pending offline job (a prompt in a file) with the Anthropic API; the answer is the JSON the prompt asks for."""
    import anthropic, offline_llm as OL
    client, n = anthropic.Anthropic(), 0
    for task in ("build", "siblings"):
        for p in OL.pending(task):
            job = json.load(open(p))
            msg = client.messages.create(model=model, max_tokens=16000, messages=[{"role": "user", "content": job["prompt"]}])
            text = "".join(b.text for b in msg.content if b.type == "text")
            m = re.search(r"[\[{].*[\]}]", text, re.S)
            try:
                ans = json.loads(m.group(0))
            except Exception:
                print("  could not parse the answer of", p)
                continue
            json.dump(ans, open(p.replace(".in.json", ".out.json"), "w"), indent=1)
            n += 1
    return n


def build(args):
    """Offline construction of one database. Rule groups need nothing; word groups need the LLM steps."""
    import triggers as TR
    from base_intents import load_database
    db = load_database(args.db)
    print(f"{args.db}: {len(TR.triggers(db))} rule groups (schema and data, no LLM)")
    if args.llm == "none":
        print("word groups skipped (--llm none): only rule groups will be used")
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("word groups need an LLM: set ANTHROPIC_API_KEY, or run with --llm none")
    import build_db as B
    for rnd in range(1, 9):
        state = B.advance(args.db)
        print(f"round {rnd}: {state}")
        if state.startswith("done"):
            return
        if answer_jobs(args.model) == 0:
            sys.exit("no job could be answered; see the messages above")
    sys.exit("construction did not finish in 8 rounds")


_DET = {}


def detect(db: str, questions: list[str]) -> list[dict]:
    """[{question, ambiguous, score, groups: [{kind, name, readings, score}]}] with the fixed rule at 0.5."""
    if not CKPT.exists():
        sys.exit(f"model file {CKPT} is missing: run `python cli.py download`")
    import detector as D
    if db not in _DET:
        try:
            _DET[db] = D.Detector(db)
        except KeyError:
            raise ValueError(f"unknown database '{db}': register it with `python cli.py add <file.sqlite>`") from None
    out = []
    for q, f in zip(questions, _DET[db].features(questions)):
        s = float(D.score(f))
        gs = [dict(kind=g["kind"], name=g.get("name", "one word, several columns or tables"), readings=g["readings"], score=round(float(g["score"]), 3)) for g in D.findings(f)]
        out.append(dict(question=q, ambiguous=s >= 0.5, score=round(s, 3), groups=gs))
    return out


def ask(args):
    try:
        print(json.dumps(detect(args.db, args.question), indent=1, ensure_ascii=False))
    except ValueError as e:
        sys.exit(str(e))


def serve(args):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                res, code = detect(body["db"], [body["question"]])[0], 200
            except SystemExit as e:
                res, code = dict(error=str(e)), 500
            except Exception as e:
                res, code = dict(error=f"{type(e).__name__}: {e}"), 400
            data = json.dumps(res, ensure_ascii=False).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data)

    print(f"listening on {args.host}:{args.port}  (POST /detect)")
    HTTPServer((args.host, args.port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("download"); p.add_argument("--repo"); p.set_defaults(f=download)
    p = sub.add_parser("add"); p.add_argument("sqlite"); p.add_argument("--name"); p.set_defaults(f=add)
    p = sub.add_parser("build"); p.add_argument("db"); p.add_argument("--llm", choices=("anthropic", "none"), default="anthropic"); p.add_argument("--model", default="claude-opus-5-5"); p.set_defaults(f=build)
    p = sub.add_parser("ask"); p.add_argument("db"); p.add_argument("question", nargs="+"); p.set_defaults(f=ask)
    p = sub.add_parser("serve"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000); p.set_defaults(f=serve)
    a = ap.parse_args(); a.f(a)
