"""Offline: turn a real question that names one member of a group into its vague ("either") form by a
minimal rewrite. usage: real_rewrite.py N_PER_DB_GROUP_CAP TOTAL"""
import sys, json, pickle, random, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/home/yuan/research/intent')
from vector_index import CACHE, _json, chat
PROMPT = """Each item has a real user question about a database, a group of schema elements that one broader
everyday word could stand for, and the one element of the group that the question actually asks about.

Rewrite the question so that it no longer says WHICH element of the group is meant: replace only the
words that point to that element with a broader everyday word or phrase that could equally mean any
element of the group (a noun, verb or adjective, as a real user who has not seen the schema would say
it; the listed "broader words" are suggestions, prefer something shorter and more natural when you can).
Keep every other word of the question exactly as it is. Do not name any element of the group.

Return null for an item when the question does not refer to the element in words that can be replaced
(for example it is only used to join or is implied), or when no broader word reads naturally.

Items:
{items}

Return JSON only: {{"rewrites": [{{"n": 1, "vague": "..." or null, "replaced": "<the original words you replaced>", "by": "<the broader words>"}}]}}"""
def run(part):
    lst="\n".join(f"{i+1}. question: {r['q']}\n   group: {', '.join(r['members'])}\n   asked element: {r['hit'][0]}\n   broader words: {r['phrase']}" for i,r in enumerate(part))
    for _ in range(3):
        try:
            raw=_json(chat(PROMPT.format(items=lst),model="gpt-5.4",max_tokens=4000)).get("rewrites",[])
            out=[]
            for x in raw:
                try: r=part[int(x['n'])-1]
                except Exception: continue
                out.append(dict(r,vague=x.get('vague'),replaced=x.get('replaced'),by=x.get('by')))
            return out
        except Exception as e: err=e
    print('failed',type(err).__name__,file=sys.stderr); return []
if __name__=="__main__":
    cap,total=int(sys.argv[1]),int(sys.argv[2])
    path=CACHE/'real_rewrites_strong.pkl'
    done=pickle.load(open(path,'rb')) if path.exists() else {}
    rows=[r for r in pickle.load(open(CACHE/'real_group_labels.pkl','rb')) if r['label']=='only']
    S={}
    for db in {r['db'] for r in rows}:
        p=CACHE/f'groups_verify3_{db}.json'
        if p.exists():
            for k,d in json.load(open(p)).items(): S[db,k]=(d['duplicates']+d['alternatives'],d['word'])
    KG=lambda r:(r['db'],"|".join(sorted(r['members'])))
    rows=[dict(r,phrase=S[KG(r)][1]+' / '+r['phrase'],strength=S[KG(r)][0]) for r in rows if S.get(KG(r),(0,))[0]>=0.5]
    rng=random.Random(0); rng.shuffle(rows)
    per=collections.Counter(); todo=[]
    K=lambda r:(r['db'],r['q'],"|".join(sorted(r['members'])))
    for r in rows:
        k=(r['db'],"|".join(sorted(r['members'])))
        if per[k]>=cap: continue
        per[k]+=1
        if K(r) not in done: todo.append(r)
        if sum(per.values())>=total: break
    print(len(todo),'to rewrite',flush=True)
    parts=[todo[i:i+10] for i in range(0,len(todo),10)]
    with ThreadPoolExecutor(16) as ex:
        for res in ex.map(run,parts):
            for x in res: done[K(x)]=x
    pickle.dump(done,open(path,'wb'))
    ok=[x for x in done.values() if x['vague']]
    print(len(done),'done',len(ok),'rewritten')
    for x in random.Random(1).sample(list(done.values()),min(25,len(done))): print('-',x['q'],'\n   ->',x['vague'],'| [%s] -> [%s] |'%(x['replaced'],x['by']),x['hit'][0],'in',x['members'])
