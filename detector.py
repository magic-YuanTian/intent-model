"""Online ambiguity detection with ONE model (joint.py).  No LLM, no embedding API.

Offline, per database (build_db.py, triggers.py):
    element groups   several columns or tables under one everyday word, with a strength in [0, 1]
    triggers         places where the same elements combine in two ways, or a gradable cut-off is unstated
Online, per question:
    the one encoder scores (question, group or trigger) -> none / named / open   (read head only since 2026-12-17)
    a group makes the question ambiguous iff it is strong (>= 0.5) and left open (>= 0.5)   [unified.decide]
    a trigger makes it ambiguous iff the model reads it as open (P(open) >= 0.5)

    from detector import Detector
    d = Detector("world_1"); d.detect(["What is the population of Singapore?"])
"""
from __future__ import annotations

import json
import os

import numpy as np

import amb_score as A
import evidence as EV
import group_rel as GR
import joint as J
import triggers as TR
import trigger_data as TD
import unified as U
from base_intents import load_database
from canon import column_classes
from vector_index import CACHE

SEED = int(os.environ.get("JOINT_SEED", "10"))


def READ(items, seed):
    """The read head of the one model; env READER_TAG swaps in a standalone reader (group_read.py) for quick data checks."""
    if os.environ.get("READER_TAG"):
        os.environ["READ_TAG"] = os.environ["READER_TAG"]
        import group_read as RD
        return RD.score_pairs(items, seed)
    return J.read_pairs(items, seed)


class Detector:
    def __init__(self, name: str, seed: int = SEED):
        import verify3 as V3
        import groups as G_
        import xenc
        self.name, self.seed = name, seed
        self.db = load_database(name)
        self.cls = column_classes(self.db)
        self.atoms = [tuple(a) for a in xenc.Schema(name).atoms]
        v1p = G_.gp("groups_verify", name)
        v1 = json.load(open(v1p)) if v1p.exists() else {}
        self.groups = []
        built = G_.gp("groups_verify3", name).exists()     # element groups need the offline construction
        for g in (V3.judged(name) if built else []):
            cm = [self.cls.get(m, m) for m in g["members"]]             # FK-merged columns -> their class
            if len(set(cm)) < len(cm):
                continue
            s = (v1.get(GR.key(g["members"]), {}).get("strength", 0.5) + g["rel"]["duplicates"] + g["rel"]["alternatives"]) / 2
            self.groups.append(dict(members=g["members"], kind=g["kind"], phrases=g.get("phrases", []), text=GR.group_text(g),
                                    raw=s, per=[U.member_atoms([m], self.atoms) for m in cm]))
        if os.environ.get("WORDS_MAX"):                                  # at most k words in the group text (training shows 0 or 1 in 78% of rows)
            k = int(os.environ["WORDS_MAX"])
            for g in self.groups: g["text"] = GR.group_text(dict(members=g["members"], kind=g["kind"], phrases=g["phrases"][:k]))
        import group_read as RD_
        self.ctx = RD_.CTX
        if os.environ.get("DUP_RULE") == "1":                            # rule, no LLM: two columns of one table equal in every row are one group
            have = {frozenset(m.lower() for m in g["members"]) for g in self.groups}
            best = max((g["raw"] for g in self.groups), default=1.0)
            for t, cols in self.db.schema().items():
                cs = list(cols)
                for i in range(len(cs)):
                    for j in range(i + 1, len(cs)):
                        mem = [f"{t}.{cs[i]}".lower(), f"{t}.{cs[j]}".lower()]
                        if frozenset(mem) not in have and all(m in self.db.columns for m in mem) and RD_.same_data(self.db, mem):
                            self.groups.append(dict(members=mem, kind="columns", phrases=[], text=GR.group_text(dict(members=mem, kind="columns")),
                                                    raw=best, per=[U.member_atoms([self.cls.get(m, m)], self.atoms) for m in mem]))
        if "rel" in self.ctx:                                            # same data or different data, right after the members as in training
            for g in self.groups:
                head, sep, tail = g["text"].partition(" ; ")
                g["text"] = head + RD_.rel_ctx(self.db, g["members"]) + sep + tail
        if "sch" in self.ctx:                                            # READ_CTX: the columns of the group's tables, as in training
            for g in self.groups: g["sch"] = RD_.sch_ctx(self.db, g["members"])
        if "val" in self.ctx:                                            # a few stored values of each member column
            for g in self.groups: g["sch"] = g.get("sch", "") + RD_.val_ctx(self.db, g["members"])
        if "desc" in self.ctx:                                           # one offline LLM sentence per member (member_desc.py)
            for g in self.groups: g["sch"] = g.get("sch", "") + RD_.desc_ctx(name, g["members"])
        top = sorted((g["raw"] for g in self.groups), reverse=True)[:3]
        self.top = max(float(np.mean(top)), 0.05) if top else 1.0
        self.triggers = [dict(t, text=TD.text(t)) for t in TR.triggers(self.db)]
        if os.environ.get("TRIG_TEXT"):                                   # readings as SQL templates (components.py): sql | both
            import components as CP
            for t in self.triggers:
                q = CP.templates(self.db, t)
                if q: t["text"] = CP.model_text(t, q, os.environ["TRIG_TEXT"])
        mode = os.environ.get("SITE_VERIFY", "0")                       # probe test (group_probes.py): 1 drops groups whose members give
        if mode in ("1", "2"):                                          # the same result here, 2 also those with an empty member
            import sqlite3                                              # (off by default: the feature caches were built without it)
            import group_probes as GP
            con = sqlite3.connect(f"file:{self.db.path}?mode=ro", uri=True)
            con.text_factory = lambda b: b.decode("utf-8", "replace")
            bad = ("same",) if mode == "1" else ("same", "different, one empty")
            ok = lambda g: GP.verify(con, self.db, g)[0] not in bad
            self.groups = [g for g in self.groups if ok(dict(source="llm word group", kind=g["kind"], slot="any", name="", members=g["members"], readings=g["members"]))]
            self.triggers = [t for t in self.triggers if ok(dict(source="schema rule", kind=t["kind"], slot=t["slot"], name=t["name"], members=t["elements"],
                                                                 readings=t["readings"], path=t.get("path")))]
            con.close()

    def features(self, questions: list[str]) -> list[dict]:
        """Per question: every group with its evidence and model outputs, every trigger with P(open)."""
        texts = [g["text"] for g in self.groups] + [t["text"] for t in self.triggers]
        ng = len(self.groups)                                            # a rule group whose wording cue is absent is 0 anyway: not scored
        need = [(qi, ti) for qi, q in enumerate(questions) for ti in range(len(texts)) if ti < ng or TR.cue_present(self.triggers[ti - ng], q)]
        P = np.zeros((len(questions), len(texts), 3)); P[:, :, 0] = 1.0
        if need:
            if self.ctx:
                import group_read as RD_
                tx = lambda qi, ti: texts[ti] + ((RD_.hint_ctx(self.db, self.groups[ti]["members"], questions[qi]) if "hint" in self.ctx else "") + self.groups[ti].get("sch", "") if ti < ng else "")
            else:
                tx = lambda qi, ti: texts[ti]
            R = np.asarray(READ([(questions[qi], tx(qi, ti)) for qi, ti in need], self.seed))
            for (qi, ti), r in zip(need, R):
                P[qi, ti] = r
        out = []
        for qi, q in enumerate(questions):
            gs = []
            for gi, g in enumerate(self.groups):
                name = A.mention(q, g["members"])
                val = EV.value_evidence(q, g["members"], self.db) if g["kind"] == "columns" else np.zeros(len(g["members"]))
                gs.append(dict(members=g["members"], e=np.maximum(name, val).tolist(), s1=g["raw"], s3=g["raw"],
                               po=float(P[qi, gi, 2]), pr=1 - float(P[qi, gi, 0])))
            ts = [dict(kind=t["kind"], slot=t["slot"], name=t["name"], readings=t["readings"],
                       open=float(P[qi, len(self.groups) + ti, 2]) if TR.cue_present(t, q) else 0.0)   # no cue, no ambiguity
                  for ti, t in enumerate(self.triggers)]
            out.append(dict(db=self.name, q=q, groups=gs, top=self.top, triggers=ts))
        return out

    def detect(self, questions: list[str]) -> list[list[dict]]:
        """Per question: the ambiguities found, each with its kind and exclusive readings (empty = clear)."""
        import components as CP
        if not hasattr(self, "_sql"):                                    # SQL template of every reading, by group name (components.py)
            self._sql = {g["name"]: g["sql"] for g in CP.all_groups(self.db) if g["source"] == "rule" and g["sql"]}
        out = [findings(f) for f in self.features(questions)]
        for r in out:
            for x in r:
                x["sql"] = self._sql.get(x.get("name")) or [f"SELECT {CP.Q(m)} FROM {CP.Q(CP.T(m))}" if "." in m else f"SELECT * FROM {CP.Q(m)}" for m in x["readings"]]
                x["differs in"] = CP.difference(x["sql"])
        return out


def findings(f: dict) -> list[dict]:
    """The ambiguities found in one question's features, best first (empty = clear)."""
    found = [dict(kind="E", slot="any", readings=d["members"], score=min(d["open"], d["strength"])) for d in U.decide(f)]
    found += [dict(kind=t["kind"], slot=t["slot"], name=t["name"], readings=t["readings"], score=t["open"])
              for t in TR.current(f) if t["open"] >= 0.5]
    return sorted(found, key=lambda x: -x["score"])


def score(f: dict, use_triggers: bool = True) -> float:
    """One number per question: the best group (min(open, strength)) or trigger (P(open))."""
    import curve as C
    s = C.our_score(f)
    return max([s] + [t["open"] for t in TR.current(f)]) if use_triggers else s


if __name__ == "__main__":
    import sys
    d = Detector(sys.argv[1])
    for q, r in zip(sys.argv[2:], d.detect(sys.argv[2:])):
        print(q)
        for x in r[:4]:
            print(f"   {x['score']:.2f} {x.get('name', 'one word, several columns or tables')} | readings differ in: {', '.join(x['differs in'])}")
            for r, q in zip(x["readings"], x["sql"]):
                print(f"        {r}\n           {q}")
