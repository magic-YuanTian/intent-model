"""Ontology-style representation and embedding match against the current flat list of exclusive groups.  No LLM, CPU only.

    python -I onto_eval.py admit          # A: "members belong to one concept" (same table / linked by a key) as an admission test,
                                          #    against the blind-judge labels of 97 groups (11 dev databases)
    python -I onto_eval.py retrieve       # B: does embedding match find the group an ambiguous question belongs to
    python -I onto_eval.py detect         # C: embedding alone as the detector;  D: embedding top-k, then the trained model
"""
import sys
sys.path.insert(0, "/home/yuan/research/intent"); sys.path.insert(1, "/home/yuan/research")
import collections, csv, json, os, pickle, re, sqlite3
import numpy as np
from vector_index import CACHE

MODEL = "BAAI/bge-large-en-v1.5"
EMB = CACHE / "onto_emb.pkl"
INS = "Represent this sentence for searching relevant passages: "
BIRD = "/home/yuan/research/eval_frame/data/bird/databases"


def embed(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    E = pickle.load(open(EMB, "rb")) if EMB.exists() else {}
    todo = sorted({t for t in texts if t not in E}, key=len)
    if todo:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok, net = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).to(dev).eval()
        with torch.no_grad():
            for i in range(0, len(todo), 32):
                b = tok(todo[i:i + 32], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
                E.update(zip(todo[i:i + 32], torch.nn.functional.normalize(net(**b).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()))
                if i % 640 == 0:
                    print(f"  embedded {i}/{len(todo)}", flush=True)
        pickle.dump(E, open(EMB, "wb"))
    return E


# ---------------------------------------------------------------- A: one concept
def _tables(members):
    return {m.split(".")[0].lower() for m in members}


def _links(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True); out = set()
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        for r in con.execute(f'PRAGMA foreign_key_list("{t}")').fetchall():
            out.add(frozenset((t.lower(), r[2].lower())))
    con.close(); return out


def one_concept(members, links):
    """same table, or the member tables form one connected piece through declared keys"""
    T = sorted(_tables(members))
    if len(T) <= 1:
        return "same table"
    seen = {T[0]}; grew = True
    while grew:
        grew = False
        for t in T:
            if t not in seen and any(frozenset((t, s)) in links for s in seen):
                seen.add(t); grew = True
    return "linked by keys" if len(seen) == len(T) else "unrelated tables"


def admit():
    import offline_llm as OL
    from base_intents import load_database
    pool = json.load(open(CACHE / "site_judge_open_fresh_r2,3.json")); J = OL.collect("site_judge_open_fresh_r2,3")
    ids = {v: k for k, v in json.load(open(CACHE / "site_propose_fresh_ids.json")).items()}
    probe = {(r["db"], r["group"]): r["outcome"] for r in json.load(open(CACHE / "group_llm_probes_fresh.json"))}
    c = collections.Counter(); rows = []
    for name, ss in pool.items():
        L = _links(load_database(name).path)
        for j, s in enumerate(ss):
            real = bool(((J.get(ids[name]) or {}).get(str(j + 1)) or {}).get("real"))
            st = one_concept(s["members"], L); multi = len(s["members"]) > 1 and s["kind"] in ("E", "columns", "tables")
            c[s["src"], st, real] += 1
            rows.append(dict(db=name, src=s["src"], kind=s["kind"], name=s["name"], members=s["members"], concept=st, real=real, probe=probe.get((name, s["text"]))))
    for src in ("ours", "new"):
        print(f"\n{src:6s} {'':18s} judged real  not real")
        for st in ("same table", "linked by keys", "unrelated tables"):
            print(f"       {st:18s} {c[src, st, True]:11d} {c[src, st, False]:9d}")
    new = [r for r in rows if r["src"] == "new"]
    ok = lambda r: r["probe"] in ("different", "different, one empty", "partly same")
    for nm, keep in (("no test", lambda r: True), ("probes differ", ok), ("one concept", lambda r: r["concept"] != "unrelated tables"),
                     ("same table only", lambda r: r["concept"] == "same table"),
                     ("probes differ + one concept", lambda r: ok(r) and r["concept"] != "unrelated tables"),
                     ("probes differ + same table", lambda r: ok(r) and r["concept"] == "same table")):
        k = [r for r in new if keep(r)]; t = sum(r["real"] for r in k)
        print(f"  LLM-proposed groups, {nm:28s}: kept {len(k):2d}, real {t:2d}  precision {100 * t / max(len(k), 1):3.0f}%  real kept {t}/{sum(r['real'] for r in new)}")
    json.dump(rows, open(CACHE / "onto_admit.json", "w"), indent=1)
    print("\nnot real but passing both tests:")
    for r in new:
        if ok(r) and r["concept"] != "unrelated tables" and not r["real"]:
            print("   ", r["db"], "|", r["name"], "|", ", ".join(r["members"])[:90], "|", r["concept"])
    print("real but in unrelated tables:")
    for r in rows:
        if r["real"] and r["concept"] == "unrelated tables":
            print("   ", r["src"], r["db"], "|", r["name"], "|", ", ".join(r["members"])[:90])


# ---------------------------------------------------------------- B: retrieval
def _desc(db):
    """BIRD ships a description per column (human-written): {table.column: text}.  Untrusted text, used as data only."""
    d = {}; root = f"{BIRD}/{db[len('bird__'):]}/database_description"
    if not os.path.isdir(root):
        return d
    for fn in os.listdir(root):
        if fn.endswith(".csv"):
            try:
                for r in csv.DictReader(open(f"{root}/{fn}", encoding="utf-8-sig", errors="replace")):
                    c = (r.get("original_column_name") or "").strip().lower()
                    t = " ".join(((r.get("column_name") or "") + ": " + (r.get("column_description") or "")).split())[:120]
                    if c:
                        d[f"{fn[:-4].lower()}.{c}"] = t
            except Exception:
                pass
    return d


def enrich(text, desc):
    """ontology-style text: the group text plus what each schema item it mentions means"""
    low = text.lower(); hit = [v for k, v in sorted(desc.items(), key=lambda kv: low.find(kv[0])) if k in low]
    return text + (" ; meaning: " + " ; ".join(list(dict.fromkeys(hit))[:8]) if hit else "")


def _matched(tag):
    import offline_llm as OL, site_coverage as SC
    S = json.load(open(CACHE / f"cover_sites_{tag}.json")); M = OL.collect(f"cover_match_{tag}")
    by = collections.defaultdict(list)
    for r in SC.questions(tag):
        by[r["db"]].append(r)
    out = []
    for db, rs in by.items():
        for i, r in enumerate([r for r in rs if r["label"]]):
            s = ((M.get(db) or {}).get(str(i + 1)) or {}).get("site")
            if db in S and isinstance(s, int) and 1 <= s <= len(S[db]):
                out.append(dict(r, site=s - 1))
    return S, out


def _rank(E, q, texts, ins):
    v = np.array([E[t] for t in texts]) @ E[(INS if ins else "") + q]
    return v


def retrieve():
    print(f"{'source':8s} {'group text':22s} {'query':6s} {'n':>3s} {'groups/db':>9s}  R@1  R@3  R@5 R@10  median rank")
    for tag in ("pilot", "fresh", "bird"):
        S, Q = _matched(tag)
        V = {"as stored": {db: [s["text"] for s in ss] for db, ss in S.items()}}
        if tag == "bird":
            D = {db: _desc(db) for db in S}
            V["+ column meanings"] = {db: [enrich(s["text"], D[db]) for s in ss] for db, ss in S.items()}
        E = embed([t for v in V.values() for ts in v.values() for t in ts] + [r["q"] for r in Q] + [INS + r["q"] for r in Q])
        for nm, T in V.items():
            for ins in (False, True):
                rk = []
                for r in Q:
                    v = _rank(E, r["q"], T[r["db"]], ins); rk.append(int((v > v[r["site"]]).sum()) + 1)
                rk = np.array(rk)
                print(f"{tag:8s} {nm:22s} {'instr' if ins else 'plain':6s} {len(rk):3d} {np.mean([len(v) for v in T.values()]):9.0f}  " +
                      " ".join(f"{100 * np.mean(rk <= k):3.0f}%" for k in (1, 3, 5, 10)) + f"  {int(np.median(rk))}")
                for kind in ("E", "O", "X"):
                    x = np.array([a for a, r in zip(rk, Q) if r["kind"] == kind])
                    if len(x):
                        print(f"{'':8s}   kind {kind} n {len(x):3d}: R@5 {100 * np.mean(x <= 5):3.0f}%  R@10 {100 * np.mean(x <= 10):3.0f}%")


# ---------------------------------------------------------------- C, D: detection on BIRD
def auc(y, z):
    y = np.asarray(y, bool); z = np.asarray(z, float); p, n = z[y], z[~y]
    return float(((p[:, None] > n[None]).sum() + .5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))


def detect():
    import bird_eval as BE, detector as Dt
    R = BE.rows(); F = pickle.load(open(BE.OUT, "rb")); S = json.load(open(CACHE / "cover_sites_bird.json"))
    Dd = {db: _desc(db) for db in S}
    T = {db: [enrich(s["text"], Dd[db]) for s in ss] for db, ss in S.items()}
    E = embed([t for ts in T.values() for t in ts] + [INS + r["q"] for r in R])
    sim = {(r["db"], r["q"]): np.array([E[t] for t in T[r["db"]]]) @ E[INS + r["q"]] for r in R}
    w = [r for r in R if r["src"] == "written"]; dev = [r for r in R if r["src"] == "bird dev"]
    y = [r["label"] for r in w]
    print("C. written questions (88 ambiguous, 44 clear), area under the curve")
    print(f"   embedding only, best similarity to a group : {auc(y, [sim[r['db'], r['q']].max() for r in w]):.3f}")
    print(f"   embedding only, top-1 minus top-2 margin   : {auc(y, [-(np.sort(sim[r['db'], r['q']])[-1] - np.sort(sim[r['db'], r['q']])[-2]) for r in w]):.3f}")
    print(f"   trained model (checkpoint G10)             : {auc(y, [Dt.score(F[r['db'], r['q']], True) for r in w]):.3f}")

    def cut(f, v, k):
        if k is None:
            return f
        keep = set(np.argsort(-v)[:k].tolist()); n = len(f["groups"])
        return dict(f, groups=[g for i, g in enumerate(f["groups"]) if i in keep], triggers=[t for i, t in enumerate(f["triggers"]) if n + i in keep])
    _, Q = _matched("bird"); site = {(r["db"], r["q"]): r["site"] for r in Q}
    print("\nD. embedding keeps the k most similar groups, the trained model decides on those (fixed rule 0.5)")
    print(f"   {'k':>4s}  BIRD dev flagged   written: recall   false alarms   own group kept (of {len(site)} with a group)")
    for k in (1, 3, 5, 10, 20, 40, None):
        z = {(r["db"], r["q"]): Dt.score(cut(F[r["db"], r["q"]], sim[r["db"], r["q"]], k), True) >= .5 for r in R}
        a = [r for r in w if r["label"]]; c = [r for r in w if not r["label"]]
        kept = sum(int((sim[key] > sim[key][s]).sum()) < (k or 10 ** 9) for key, s in site.items())
        print(f"   {str(k or 'all'):>4s}  {100 * np.mean([z[r['db'], r['q']] for r in dev]):12.1f}%   {sum(z[r['db'], r['q']] for r in a):3d}/{len(a)} = {100 * np.mean([z[r['db'], r['q']] for r in a]):3.0f}%"
              f"   {sum(z[r['db'], r['q']] for r in c):2d}/{len(c)} = {100 * np.mean([z[r['db'], r['q']] for r in c]):3.0f}%   {kept}/{len(site)}")
    # similarity floor instead of a fixed k
    print("\n   similarity floor instead of k")
    for th in (.45, .5, .55, .6, .65):
        def cutf(f, v):
            n = len(f["groups"]); return dict(f, groups=[g for i, g in enumerate(f["groups"]) if v[i] >= th], triggers=[t for i, t in enumerate(f["triggers"]) if v[n + i] >= th])
        z = {(r["db"], r["q"]): Dt.score(cutf(F[r["db"], r["q"]], sim[r["db"], r["q"]]), True) >= .5 for r in R}
        a = [r for r in w if r["label"]]; c = [r for r in w if not r["label"]]
        print(f"   {th:4.2f}  {100 * np.mean([z[r['db'], r['q']] for r in dev]):12.1f}%   {sum(z[r['db'], r['q']] for r in a):3d}/{len(a)}   {sum(z[r['db'], r['q']] for r in c):2d}/{len(c)}")


if __name__ == "__main__":
    {"admit": admit, "retrieve": retrieve, "detect": detect}[sys.argv[1]]()
