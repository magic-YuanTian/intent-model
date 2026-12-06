"""Offline: more varied vague rewrites of real questions (strong groups), with broader words that are
NOT in the group's phrase list. Cache: .cache/real_rewrites_var.pkl  {(db, q, group key): [dict(vague, by)]}"""
import sys, json, pickle
from concurrent.futures import ThreadPoolExecutor
from vector_index import CACHE, _json, chat
PROMPT = """Each item has a real user question about a database, a group of schema elements, and the one element
of the group that the question asks about.

For each item write THREE different rewrites of the question in which it is no longer clear WHICH element
of the group is meant. In each rewrite, replace only the words that point to the asked element by a
looser everyday expression that could equally mean any element of the group, and keep every other word
exactly as it is. The three rewrites must use three different expressions:
  a) a plain everyday noun
  b) a verb or adjective phrasing (for example "how is it rated", "where is it located", "the most experienced")
  c) a loose, colloquial or indirect word, the kind a user who has never seen the schema would pick
Do not use any of the "listed words", and do not name any element of the group. A rewrite may be null
when no natural wording of that kind exists.

Items:
{items}

Return JSON only: {{"items": [{{"n": 1, "rewrites": [{{"vague": "...", "by": "<the expression used>"}}]}}]}}"""
K = lambda r: (r['db'], r['q'], "|".join(sorted(r['members'])))
def run(part):
    lst = "\n".join(f"{i+1}. question: {r['q']}\n   group: {', '.join(r['members'])}\n   asked element: {r['hit'][0]}\n   listed words: {r['phrase']}" for i, r in enumerate(part))
    for _ in range(3):
        try:
            raw = _json(chat(PROMPT.format(items=lst), model="gpt-5.4", max_tokens=6000)).get("items", [])
            out = {}
            for x in raw:
                try: r = part[int(x['n']) - 1]
                except Exception: continue
                out[K(r)] = [dict(vague=str(v['vague']), by=str(v.get('by') or '')) for v in (x.get('rewrites') or []) if v and v.get('vague')]
            return out
        except Exception as e: err = e
    print('failed', type(err).__name__, file=sys.stderr); return {}
if __name__ == "__main__":
    path = CACHE / 'real_rewrites_var.pkl'
    done = pickle.load(open(path, 'rb')) if path.exists() else {}
    src = [x for x in pickle.load(open(CACHE / 'real_rewrites_strong.pkl', 'rb')).values() if x['vague']]
    todo = [x for x in src if K(x) not in done]
    print(len(todo), 'questions', flush=True)
    with ThreadPoolExecutor(16) as ex:
        for res in ex.map(run, [todo[i:i+8] for i in range(0, len(todo), 8)]): done.update(res)
    pickle.dump(done, open(path, 'wb'))
    import random
    print(len(done), 'questions,', sum(len(v) for v in done.values()), 'rewrites')
    for k in random.Random(0).sample(sorted(done), 10): print('-', k[1], '|', k[2], '\n    ', ' || '.join(f"[{v['by']}] {v['vague']}" for v in done[k]))
