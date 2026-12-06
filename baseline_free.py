"""Training-free detector: offline ambiguity sites + a public embedding model, cosine similarity and entropy.
No model is trained and no LLM is used online.
  site      = an element group judged strong offline (strength >= 0.5), or a structural site whose cue is in the question
  readings  = the exclusive readings of the site, as text
  p         = softmax(cos(question, reading) / TAU);  H = entropy(p) / log(#readings)
  site score = H if max cos >= THETA else 0;  question score = max over sites;  ambiguous iff score >= B
TAU, THETA, B are chosen once on the dev sets (AmbiQT dev, AMBROSIA few-shot scope / attachment) and then fixed.
usage: python baseline_free.py            # env FREE_MODEL (default BAAI/bge-large-en-v1.5)"""
import itertools, os, pickle
import numpy as np, torch
import ambrosia as A, baseline_llm2 as B2, triggers as T
from vector_index import CACHE

MODEL = os.environ.get("FREE_MODEL", "BAAI/bge-large-en-v1.5")
EMB = CACHE / f"free_emb_{MODEL.split('/')[-1]}.pkl"


def text(r: str) -> str:
    return r.replace(".", " ").replace("_", " ") if " " not in r else r.replace("_", " ")


def sites(f: dict) -> list[list[str]]:
    out = [[text(m) for m in g["members"]] for g in f["groups"] if min(1.0, (g["s1"] + g["s3"]) / 2 / f["top"]) >= 0.5]
    out += [[text(r) for r in t["readings"]] for t in f["triggers"] if T.cue_present(t, f["q"])]
    return [s for s in out if len(s) > 1]


def embed(texts: list[str]) -> dict:
    from transformers import AutoModel, AutoTokenizer
    E = pickle.load(open(EMB, "rb")) if EMB.exists() else {}
    todo = sorted({t for t in texts if t not in E}, key=len)
    if todo:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tok, net = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).to(dev).eval()
        with torch.no_grad():
            for i in range(0, len(todo), 128):
                b = tok(todo[i:i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
                v = torch.nn.functional.normalize(net(**b).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()
                E.update(zip(todo[i:i + 128], v))
        pickle.dump(E, open(EMB, "wb"))
    return E


def sims(F: list[dict]) -> list[list[np.ndarray]]:
    S = [sites(f) for f in F]
    E = embed([f["q"] for f in F] + [r for s in S for site in s for r in site])
    return [[np.array([E[r] for r in site]) @ E[f["q"]] for site in s] for f, s in zip(F, S)]


def score(C: list[list[np.ndarray]], tau: float, theta: float) -> np.ndarray:
    out = []
    for c in C:
        best = 0.0
        for x in c:
            if x.max() >= theta:
                p = np.exp((x - x.max()) / tau); p /= p.sum()
                best = max(best, float(-(p * np.log(p + 1e-12)).sum() / np.log(len(x))))
        out.append(best)
    return np.array(out)


def prf(y, p):
    tp = (y & p).sum()
    return 100 * (y == p).mean(), 200 * tp / max(y.sum() + p.sum(), 1), 100 * tp / max(p.sum(), 1), 100 * tp / max(y.sum(), 1)


if __name__ == "__main__":
    data = {}
    F = pickle.load(open(CACHE / "detfeats_G10_ambiqt-dev.pkl", "rb"))
    data["dev AmbiQT"] = (F, np.array([bool(f["label"]) for f in F]))
    K = pickle.load(open(CACHE / "evalkinds_G10_scope_att.pkl", "rb"))
    rows = A.test_rows(types=("scope", "attachment"), split="few_shot_examples")
    data["dev AMBROSIA"] = ([K[(r["db"], r["question"])] for r in rows], np.array([r["label"] for r in rows]))
    K = pickle.load(open(CACHE / "evalkinds_G10_scope_att_test.pkl", "rb"))
    for name in ("scope", "attachment"):
        it = [x for x in B2.items("amb") if x[0] == name]
        data[f"test AMBROSIA {name}"] = ([K[(db, q)] for _, db, q, _ in it], np.array([bool(y) for *_, y in it]))
    for s in ("ambiqt-heldout", "ambiqt-tables"):
        by = {(f["db"], f["q"]): f for f in pickle.load(open(CACHE / f"detfeats_G10_{s}.pkl", "rb"))}
        it = [x for x in B2.items("ambiqt") if x[0] == s]
        data[f"test AmbiQT {s[7:]}"] = ([by[(db, q)] for _, db, q, _ in it], np.array([bool(y) for *_, y in it]))
    C = {k: sims(f) for k, (f, _) in data.items()}
    for k, (f, y) in data.items():
        print(f"{k:24s} n {len(y):4d} amb {y.sum():4d} | questions with a site: {100 * np.mean([len(c) > 0 for c in C[k]]):.0f}%")
    dev = [k for k in data if k.startswith("dev")]
    grid = itertools.product((0.01, 0.02, 0.05, 0.1), (0.0, 0.3, 0.4, 0.5, 0.6), np.arange(0.5, 1.0, 0.02))
    best = max((np.mean([prf(data[k][1], score(C[k], tau, th) >= b)[1] for k in dev]), tau, th, float(b)) for tau, th, b in grid)
    _, tau, th, b = best
    print(f"chosen on dev: TAU {tau} THETA {th} B {b:.2f} (mean dev F1 {best[0]:.1f})")
    P = {k: score(C[k], tau, th) >= b for k in data}
    for k in data:
        print(f"{k:24s} acc %.1f F1 %.1f P %.0f R %.0f" % prf(data[k][1], P[k]))
    for name, ks in (("AMBROSIA (429)", [k for k in data if k.startswith("test AMBROSIA")]), ("AmbiQT (300)", [k for k in data if k.startswith("test AmbiQT")])):
        print(f"{name:24s} acc %.1f F1 %.1f P %.0f R %.0f" % prf(np.concatenate([data[k][1] for k in ks]), np.concatenate([P[k] for k in ks])))
