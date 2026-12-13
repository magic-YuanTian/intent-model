"""IntentRL-4B on complete test sets (vLLM).  Prompt, system prompt and decoding as ext_intentrl.py (the authors' files;
temperature 0.7, top-k 20, top-p 0.8, at most 2500 new tokens, seed 42); flag = its SQL queries give at least two different
results on the database.  Context: AMBROSIA's dump with all rows; AmbiQT (Spider databases, too large for all rows): the
CREATE statements only.  The 440 re-split questions reuse ext_intentrl.py's run (context with rows).

    CUDA_VISIBLE_DEVICES=<gpu> python -I full_intentrl.py <amb3819|ambiqt-heldout|ambiqt-tables> ...
        -> .cache/full_flags_intentrl_<set>.json {question id of full_llm.items: flag}
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yaml
import ext_intentrl as X


def run(s, llm, sp, user, system):
    import full_llm as FL, ext_baselines as EB
    from base_intents import load_database
    from vector_index import CACHE
    I = FL.items(s); cache = {}
    def context(x):
        if x["text"]: return x["text"]
        if x["db"] not in cache: cache[x["db"]] = X.dump(load_database(x["db"]).path, rows=False)
        return cache[x["db"]]
    conv = [[{"role": "system", "content": system}, {"role": "user", "content": user.format(schema=context(x), question=x["q"])}] for x in I]
    outs = llm.chat(conv, sp, use_tqdm=False)
    F, R = {}, []
    for x, o in zip(I, outs):
        q = X.sqls(o.outputs[0].text); f, n = EB.flag(x["db"], q); F[str(x["id"])] = bool(f); R.append(dict(id=x["id"], sql=q, distinct=n))
    json.dump(F, open(CACHE / f"full_flags_intentrl_{s}.json", "w")); json.dump(R, open(CACHE / f"full_intentrl_{s}.json", "w"))
    print(s, len(I), "questions, flagged", sum(F.values()), flush=True)


if __name__ == "__main__":
    from vllm import LLM, SamplingParams
    user = yaml.safe_load(open(f"{X.REPO}/user_prompt/ambrosia_ambig.yaml"))["template"]
    system = yaml.safe_load(open(f"{X.REPO}/system_prompt/default_concise.yaml"))["content"]
    llm = LLM(X.W, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.85, seed=42)
    sp = SamplingParams(temperature=0.7, top_k=20, top_p=0.8, max_tokens=2500, seed=42)
    for s in sys.argv[1:]:
        run(s, llm, sp, user, system)
