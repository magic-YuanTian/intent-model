"""IntentRL-4B (public weights, irisaparina/IntentRL-Ambig-Text2SQL-4B) on the 440 questions of ext_baselines.py.

Prompt, system prompt and decoding as in the authors' repository (config/user_prompt/ambrosia_ambig.yaml,
system_prompt/default_concise.yaml, generation_config.json: temperature 0.7, top-k 20, top-p 0.8; max 2500 new tokens, seed 42).
Context "full" = their database dump with all rows (CREATE statements plus one INSERT per table); "schema" = the CREATE
statements only.  The repository is only read (prompt files); nothing of it is executed.

    CUDA_VISIBLE_DEVICES=<gpu> python -I ext_intentrl.py <full|schema> [batch]   -> .cache/ext440_intentrl_<ctx>.json, ext440_flags_intentrl_<ctx>.json
"""
import json, os, re, sqlite3, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yaml

REPO, W = "data/baselines_ext/repos/intentRL/config", "data/baselines_ext/intentrl_weights"


def dump(path, rows=True):
    """The authors' dump_database_raw + merge_all_insert_statements, re-written (same output format)."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True); ins, out = {}, ""
    if not rows:                                                          # CREATE statements only (iterdump would read every row)
        out = "".join(r[0].strip() + ";\n" for r in con.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"))
        con.close(); return out
    for line in con.iterdump():
        if "INSERT INTO " in line:
            t = line[line.find("INSERT INTO ") + 12:line.find(" VALUES(")]
            if t != '"sqlite_sequence"':
                ins.setdefault(t, []).append(line[line.find("VALUES") + 6:-1])
        elif "BEGIN TRANSACTION" in line or "COMMIT" in line or "DELETE" in line:
            continue
        else:
            out += line + "\n"
    for t, vals in ins.items() if rows else ():
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({t});")]
        out += f"INSERT INTO {t} (" + ",".join(cols) + ") VALUES " + ",".join(vals) + ";\n"
    con.close()
    return out


def sqls(text):
    a = text.split("<answer>")[-1] if "<answer>" in text else text.split("</think>")[-1]
    return [s.strip() for s in re.findall(r"```sql\s*(.*?)```", a, flags=re.S | re.I) if s.strip()]


def main(ctx="full", batch="8"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import ext_baselines as EB
    from base_intents import load_database
    user = yaml.safe_load(open(f"{REPO}/user_prompt/ambrosia_ambig.yaml"))["template"]
    system = yaml.safe_load(open(f"{REPO}/system_prompt/default_concise.yaml"))["content"]
    I = EB.items(); cache = {}
    def context(x):
        if ctx == "full" and x.get("dump"):                               # the dump stored in the authors' file
            return x["dump"]
        if x["db"] not in cache:
            cache[x["db"]] = dump(load_database(x["db"]).path, rows=ctx == "full")
        return cache[x["db"]]
    tok = AutoTokenizer.from_pretrained(W); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(W, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    P = [tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user.format(schema=context(x), question=x["q"])}],
                                 tokenize=False, add_generation_prompt=True) for x in I]
    order = sorted(range(len(P)), key=lambda i: len(P[i])); out = [None] * len(P); torch.manual_seed(42)
    print("prompt tokens: median", sorted(len(tok(p).input_ids) for p in P)[len(P) // 2], flush=True)
    for lo in range(0, len(order), int(batch)):
        idx = order[lo:lo + int(batch)]
        enc = tok([P[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=2500, do_sample=True, temperature=0.7, top_k=20, top_p=0.8)
        for i, row in zip(idx, g):
            out[i] = tok.decode(row[enc.input_ids.shape[1]:], skip_special_tokens=True)
        print(lo + len(idx), "/", len(P), flush=True)
    from vector_index import CACHE
    R, F = [], []
    for x, o in zip(I, out):
        q = sqls(o); f, n = EB.flag(x["db"], q)
        R.append(dict(db=x["db"], q=x["q"], y=x["y"], type=x["type"], text=o, sql=q, distinct=n)); F.append([x["db"], x["q"], f])
    json.dump(R, open(CACHE / f"ext440_intentrl_{ctx}.json", "w"), indent=1); json.dump(F, open(CACHE / f"ext440_flags_intentrl_{ctx}.json", "w"))
    print("outputs per question", sum(len(r["sql"]) for r in R) / len(R), "| distinct results per question", sum(r["distinct"] for r in R) / len(R))


if __name__ == "__main__":
    main(*sys.argv[1:])
