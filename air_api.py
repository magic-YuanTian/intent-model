"""AIR baseline through the Anthropic API, for a machine with an API key.  Same stages, prompts, thresholds and few-shot
examples as ext_llm.py (re-implemented from arXiv 2610.24248): Anchor -> up to four Adversary rounds -> one SQL per
interpretation (up to three attempts on an execution error) -> flag = at least two different execution results.

    ANTHROPIC_API_KEY=... python air_api.py <opus|sonnet|haiku> <amb440|amb3819|ambiqt-heldout|ambiqt-tables> [workers]
        -> .cache/full_flags_air_<model>_<set>.json   (read by `python full_llm.py report`)

Resumable: answers are files under .cache/llm_jobs/ext_air_<label>_<stage>/, so a rerun continues where it stopped.
"""
import concurrent.futures, json, re, sys
import anthropic
import ext_llm as L, full_llm as FL, offline_llm as OL
from vector_index import CACHE

MODELS = dict(opus="claude-opus-5-5", sonnet="claude-sonnet-5-5", haiku="claude-haiku-5-5")


def questions_for(s):
    """The question list in the form ext_llm expects: id, db, q, y, type, ctx, dump."""
    if s == "amb440":
        return L.questions
    import ext_intentrl as X
    from base_intents import load_database
    cache = {}

    def q(n=None):
        out = []
        for x in FL.items(s):
            d = x["text"]
            if d is None:                                     # AmbiQT: CREATE statements of the Spider database
                if x["db"] not in cache: cache[x["db"]] = X.dump(load_database(x["db"]).path, rows=False)
                d = cache[x["db"]]
            out.append(dict(x, dump=d))
        return out[:int(n)] if n else out
    return q


def answer(client, model, path):
    job = json.load(open(path))
    with client.messages.stream(model=model, max_tokens=32000, messages=[{"role": "user", "content": job["prompt"]}]) as st:
        msg = st.get_final_message()
    text = "".join(b.text for b in msg.content if b.type == "text")
    m = re.search(r"\{.*\}", text, re.S)
    try:
        ans = json.loads(m.group(0))
    except Exception:
        return f"unparsed {path}"
    json.dump(ans, open(path.replace(".in.json", ".out.json"), "w"))
    return msg.usage.input_tokens + msg.usage.output_tokens


def main(model, s, workers="8"):
    label = model if s == "amb440" else f"{model}_{s}"
    L.questions = questions_for(s)
    Q = L.questions(); client = anthropic.Anthropic(); used = 0
    for _ in range(12):
        st = L.air_state(label, Q)
        print("stage:", st["stage"], flush=True)
        if st["stage"] == "done":
            break
        L.export("air", label)
        pend = [p for d in sorted(OL.ROOT.glob(f"ext_air_{label}_*")) if d.is_dir() for p in OL.pending(d.name)]
        with concurrent.futures.ThreadPoolExecutor(int(workers)) as ex:
            for r in ex.map(lambda p: answer(client, MODELS[model], p), pend):
                if isinstance(r, str): print(r, flush=True)
                else: used += r
        print(f"  {len(pend)} jobs answered, tokens so far {used:,}", flush=True)
    st = L.air_state(label, Q)
    assert st["stage"] == "done", st["stage"]
    import ext_baselines as EB
    flags = {str(x["id"]): bool(EB.flag(x["db"], [q for q in st["sql"][x["id"]] if q])[0]) for x in Q}
    json.dump(flags, open(CACHE / f"full_flags_air_{model}_{s}.json", "w"))
    print(f"{s}: {len(flags)} questions, flagged {sum(flags.values())}, tokens {used:,}")


if __name__ == "__main__":
    main(*sys.argv[1:])
