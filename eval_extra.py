"""Three extra measurements of the one-model detector (no LLM, no training).

    ordinary   flag rate on questions that were written for one SQL query: Spider dev (databases with the full
               offline construction) and the unambiguous questions of AmbiQT / AMBROSIA, all channels
    locate     when an ambiguous question is flagged, is the flagged site the annotated one?
               generated tests (the site the question was written for), independent sets (the site Opus matched)
    speed      (question, site) pairs per question and time per question

    python eval_extra.py ordinary|locate|speed      # env JOINT_TAG / JOINT_SEED choose the checkpoint
"""
import collections, json, os, sys, time
import numpy as np
import detector as D, detector_eval as DE, eval_kinds as EK, unified as U
from vector_index import CACHE

pct = lambda xs: f"{100 * np.mean(xs):.1f}% ({int(sum(xs))}/{len(xs)})" if len(xs) else "-"


def spider_dev():
    rows = json.load(open("data/AmbiQT/spider/dev.json"))
    return [(r["db_id"], r["question"]) for r in rows if (CACHE / f"groups_verify3_{r['db_id']}.json").exists()]


def ordinary():
    P = spider_dev()
    F = EK.cached("spider_dev", lambda: EK.feats(P))
    fl = [D.findings(F[p]) for p in P]
    print(f"Spider dev, {len({n for n, _ in P})} databases with the offline construction: flagged {pct([bool(x) for x in fl])}")
    c = collections.Counter(x[0]["kind"] for x in fl if x)
    print("   kind of the top finding:", dict(c))
    c = collections.Counter((x[0].get("name") or "word group").split(" ")[0] + " " + x[0]["kind"] for x in fl if x)
    print("   by site type:", c.most_common(8))
    by = collections.defaultdict(list)
    for (n, _), x in zip(P, fl):
        by[n].append(bool(x))
    print("   per database:", {n: f"{sum(v)}/{len(v)}" for n, v in by.items()})
    json.dump([dict(db=n, q=q, found=x) for (n, q), x in zip(P, fl)], open(CACHE / f"extra_ordinary_{DE.TAG}_{D.SEED}.json", "w"), indent=1)
    sp = json.load(open("ambrosia_split.json"))
    for s in U.SPLITS:
        Fs = DE.feats(s)
        for name, dbs in ([(s, None)] if s != "ambrosia-test" else [("ambrosia vague, our dev half", set(sp["build"])), ("ambrosia vague, our test half", set(sp["final"]))]):
            cl = [f for f in Fs if not f["label"] and (dbs is None or f["db"] in dbs)]
            print(f"{name:32s} unambiguous questions flagged: word groups only {pct([D.score(f, False) >= .5 for f in cl])} | all channels {pct([bool(D.findings(f)) for f in cl])}")
    import ambrosia as A
    rows = A.test_rows(types=("scope", "attachment"), split="test")
    F = EK.cached("scope_att_test", lambda: EK.feats([(r["db"], r["question"]) for r in rows]))
    for typ, ok in EK.CHANNEL.items():
        cl = [F[(r["db"], r["question"])] for r in rows if r["ambig_type"] == typ and not r["label"]]
        print(f"ambrosia {typ:10s} test       unambiguous questions flagged: matching channel {pct([any(t['open'] >= .5 for t in f['triggers'] if ok(t)) for f in cl])} | all channels {pct([bool(D.findings(f)) for f in cl])}")


def same(x: dict, kind: str, text: str, elements) -> bool:
    """Is finding x the annotated site? A structural site by its name, a word group by two shared elements."""
    if x["kind"] != kind:
        return False
    if "name" in x:
        return text.split(" ; readings")[0].split(": ", 1)[-1].strip() == x["name"]
    return len(set(x["readings"]) & set(elements)) >= 2


def report(name, rows):
    """rows: (kind, findings, is the top one right, is any one right)"""
    print(f"== {name}")
    print(f"{'kind':5s} {'ambiguous':>9s} {'flagged':>16s} {'top site right':>18s} {'a flagged site right':>22s} {'top kind right':>18s} {'flagged and located':>20s}")
    for k in ("E", "O", "X", "all"):
        rs = [r for r in rows if k == "all" or r[0] == k]; fl = [r for r in rs if r[1]]
        print(f"{k:5s} {len(rs):9d} {pct([bool(r[1]) for r in rs]):>16s} {pct([r[2] for r in fl]):>18s} {pct([r[3] for r in fl]):>22s} "
              f"{pct([r[1][0]['kind'] == r[0] for r in fl]):>18s} {pct([bool(r[1]) and r[3] for r in rs]):>20s}")


def locate():
    for tag, cache in (("test", "gen"), ("test2", "gen2")):
        g = [r for r in json.load(open(CACHE / f"trigdata_{tag}.json")) if r["label"] == "open"]
        F = EK.feats([(r["db"], r["q"]) for r in g])
        rows = []
        for r in g:
            x = D.findings(F[(r["db"], r["q"])]); ok = [same(y, r["kind"], r["trigger"], r["elements"]) for y in x]
            rows.append((r["kind"], x, bool(ok and ok[0]), any(ok)))
        report(f"generated {tag}", rows)
    for tag in ("pilot", "fresh"):
        Q = [r for r in json.load(open(CACHE / f"cover_result_{tag}.json")) if r["label"] and r.get("site")]
        F = EK.feats([(r["db"], r["q"]) for r in Q])
        rows = []
        for r in Q:
            s = r["site"]; x = D.findings(F[(r["db"], r["q"])])
            el = [m.strip() for m in s["text"].split("elements:")[-1].split("(words")[0].split("|")] if s["type"] == "group" else []
            ok = [same(y, s["kind"], s["text"], el) if s["type"] == "trigger" or "name" not in y else False for y in x]
            rows.append((r["kind"], x, bool(ok and ok[0]), any(ok)))
        report(f"independent set {tag} (questions that have a site)", rows)


def speed():
    import torch
    P = spider_dev(); by = collections.defaultdict(list)
    for n, q in P:
        by[n].append(q)
    dets = {n: D.Detector(n) for n in by}
    sites = {n: len(d.groups) + len(d.triggers) for n, d in dets.items()}
    print("device:", "GPU" if torch.cuda.is_available() else f"CPU ({torch.get_num_threads()} threads)")
    print(f"sites per database: mean {np.mean(list(sites.values())):.0f}, min {min(sites.values())}, max {max(sites.values())}")
    one = [(n, q) for n, qs in by.items() for q in qs[:int(os.environ.get("PER_DB", "5"))]]
    dets[one[0][0]].features([one[0][1]])                                   # load the model
    ts = []
    for n, q in one:
        t = time.perf_counter(); dets[n].features([q]); ts.append(time.perf_counter() - t)
    print(f"one question at a time, {len(ts)} questions: median {1000 * np.median(ts):.0f} ms, mean {1000 * np.mean(ts):.0f} ms, max {1000 * max(ts):.0f} ms")
    if torch.cuda.is_available():
        t = time.perf_counter(); n = 0
        for d, qs in by.items():
            dets[d].features(qs[:40]); n += len(qs[:40])
        print(f"batched, {n} questions: {1000 * (time.perf_counter() - t) / n:.1f} ms per question")
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    {"ordinary": ordinary, "locate": locate, "speed": speed}[sys.argv[1]]()
