"""Is the offline construction of the word groups sensitive to the large model that does it?

The stored word groups of the evaluation databases were proposed and rated on 2026-11-24 by GPT-5.4 through a gateway
that no longer exists.  Here the same steps (groups.PROPOSE, groups.COMPLETE, the two strength judges groups.VERIFY and
verify3.PROMPT) are run again from scratch by another model for the 21 databases of AMBROSIA's few-shot split, through
subagents.  The database name is hidden from the model (an AMBROSIA name contains the vague word).  Look-alike and sibling
groups are taken from the stored build; their strength is judged again with the rest.  The reading model is not changed.

    python rebuild_model.py export <model>     # next round for every database (run, answer, run again: 3 rounds)
    python rebuild_model.py report <model>     # few-shot word questions with this build ("stored" = the GPT-5.4 build)
"""
import hashlib, json, os, pickle, sys

MODEL = sys.argv[2]
if MODEL != "stored":
    os.environ["GROUP_TAG"] = MODEL
import numpy as np
import offline_llm as OL
from vector_index import CACHE

TASK = f"rebuild_{MODEL}"
DBS = json.load(open(os.environ.get("REBUILD_DBS") or CACHE / "strength6_dbs.json"))     # default: the 21 few-shot databases


class Pending(BaseException):
    pass


def chat_for(name, allow=True):
    def chat(prompt, **_):
        p = prompt.replace(name, "db")
        assert "amb__" not in p
        jid = hashlib.sha1(p.encode()).hexdigest()[:16]
        out = OL.ROOT / TASK / f"{jid}.out.json"
        if out.exists():
            return json.dumps(json.load(open(out)))
        assert allow, "an answer is missing"
        OL.export(TASK, {jid: p})
        raise Pending(jid)
    return chat


def patch(name, allow=True):
    import confusable, groups as G, verify3 as V3
    for m in (confusable, G, V3):
        m.chat = chat_for(name, allow)
    return G, V3


def export():
    waiting = 0
    for name in DBS:
        G, V3 = patch(name)
        try:
            G.groups(name)
        except Pending:
            waiting += 1; continue
        for step in (() if os.environ.get("NO_STRENGTH") == "1" else (G.verified, V3.judged)):
            try:
                step(name)
            except Pending:
                waiting += 1
    jobs = sorted(p for p in (OL.ROOT / TASK).glob("*.in.json") if not p.with_name(p.name.replace(".in.json", ".out.json")).exists())
    print(f"{TASK}: {waiting} steps wait, {len(jobs)} jobs pending, prompt tokens about {sum(len(json.load(open(p))['prompt']) for p in jobs) // 4}")
    for p in jobs:
        print(p)


def nostrength():
    """Copies the proposed groups of this build to the build <model>_ns, where every group has strength 1: the strength
    judges are not used and the reading model alone decides (use with GROUP_TAG=<model>_ns GROUP_ONLY=1)."""
    import groups as G
    src, dst = CACHE / f"groups_build_{MODEL}", CACHE / f"groups_build_{MODEL}_ns"; dst.mkdir(exist_ok=True); n = k = 0
    key = lambda g: "|".join(sorted(g["members"]))
    for p in sorted(src.glob("groups_*.json")):
        name = p.name[len("groups_"):-5]
        if name.startswith(("raw_", "verify")): continue
        gs = json.load(open(p)); n += 1; k += len(gs)
        json.dump(gs, open(dst / f"groups_{name}.json", "w"), indent=1)
        json.dump({key(g): {"strength": 1.0, "word": ""} for g in gs}, open(dst / f"groups_verify_{name}.json", "w"))
        json.dump({key(g): dict(duplicates=0.0, alternatives=1.0, parts=0.0, different=0.0, word="") for g in gs}, open(dst / f"groups_verify3_{name}.json", "w"))
    print(f"{dst}: {n} databases, {k} groups ({k / max(n, 1):.1f} per database)")


def report():
    import detector as D, emb_match as M, triggers as TR
    F0 = pickle.load(open(CACHE / "detfeats_AW10_ambrosia-dev.pkl", "rb"))
    by = {}
    for f in F0:
        by.setdefault(f["db"], []).append(f)
    F, y, ng, ns = [], [], [], []
    for name, fs in by.items():
        G, V3 = patch(name, allow=False)
        det = D.Detector(name)
        out = det.features([f["q"] for f in fs])
        F += out; y += [bool(f["label"]) for f in fs]
        ng.append(len(det.groups)); ns.append(sum(1 for g in det.groups if min(1.0, g["raw"] / det.top) >= .5))
    y = np.array(y); s = np.array([D.score(f) for f in F]); w = np.array([D.score(f, False) for f in F])
    print(f"[{MODEL}] {len(F)} few-shot word questions ({y.sum()} ambiguous), {len(by)} databases | word groups per database {np.mean(ng):.1f}, "
          f"strong {np.mean(ns):.1f}")
    print(f"   all groups {M.prf(y, s >= .5)} | word groups only {M.prf(y, w >= .5)} | AUROC word {M.auroc(y, w):.3f}")
    pickle.dump(F, open(CACHE / f"rebuild_feats_{MODEL}.pkl", "wb"))


if __name__ == "__main__":
    {"export": export, "nostrength": nostrength, "report": report}[sys.argv[1]]()
