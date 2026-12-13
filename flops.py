"""Compute per question, as forward FLOPs = 2 x non-embedding parameters x tokens processed (attention over the sequence is
left out; it adds a few percent at these lengths).  Tokens are counted with each model's own tokenizer on a sample of
questions of each set.

    python flops.py            # prints tokens and GFLOPs per question for ours (base, large) and IntentRL-4B, per set
"""
import json, random, sys
import numpy as np
import full_llm as FL
from vector_index import CACHE

NONEMB = {"DeBERTa-v3-base": 85.5e6, "DeBERTa-v3-large": 302.8e6, "IntentRL-4B": 3.64e9}   # total minus token embeddings (measured)


def ours_tokens(s, n=60):
    """Tokens the encoder reads for one question: every (question, group text) pair that is scored, plus the
    (question, schema item) pairs of the role head when the database has word groups."""
    import detector as D, joint as J, triggers as TR, xenc, groups as G, verify3 as V3, confusable
    def no(*a, **k): raise RuntimeError("no LLM call")
    G.chat = V3.chat = confusable.chat = no
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-large")
    I = FL.items(s); random.Random(0).shuffle(I); out = []; dets = {}
    for x in I[:n]:
        if x["db"] not in dets: dets[x["db"]] = D.Detector(x["db"])
        d = dets[x["db"]]; q = x["q"]
        texts = [g["text"] for g in d.groups] + [t["text"] for t in d.triggers if TR.cue_present(t, q)]
        k = sum(len(tok(q, t, truncation=True, max_length=J.READ_LEN).input_ids) for t in texts)
        if d.groups:
            sch = J._schema(x["db"])
            k += sum(len(tok(q, sch.text[i], truncation=True, max_length=xenc.MAX_LEN).input_ids) for i in sch.items)
        out.append(k)
    return float(np.mean(out))


def intentrl_tokens(s, n=60):
    import ext_intentrl as X, yaml
    from transformers import AutoTokenizer
    from base_intents import load_database
    tok = AutoTokenizer.from_pretrained(X.W)
    user = yaml.safe_load(open(f"{X.REPO}/user_prompt/ambrosia_ambig.yaml"))["template"]
    system = yaml.safe_load(open(f"{X.REPO}/system_prompt/default_concise.yaml"))["content"]
    I = FL.items(s); random.Random(0).shuffle(I); pr = []
    for x in I[:n]:
        ctx = x["text"] or X.dump(load_database(x["db"]).path, rows=False)
        pr.append(len(tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user.format(schema=ctx, question=x["q"])}], tokenize=True, add_generation_prompt=True)))
    gen = [len(tok(r["text"]).input_ids) for r in json.load(open(CACHE / "ext440_intentrl_full.json"))]
    return float(np.mean(pr)), float(np.mean(gen))


if __name__ == "__main__":
    res = {}
    for s in ("amb3819", "ambiqt-heldout", "ambiqt-tables", "bird"):
        t = ours_tokens(s); p, g = intentrl_tokens(s)
        res[s] = dict(ours_tokens=t, intentrl_prompt=p, intentrl_generated=g,
                      **{f"GFLOPs {m}": 2 * NONEMB[m] * (t if m.startswith("DeBERTa") else p + g) / 1e9 for m in NONEMB})
        print(s, {k: round(v, 1) for k, v in res[s].items()}, flush=True)
    json.dump(res, open(CACHE / "flops.json", "w"), indent=1)
