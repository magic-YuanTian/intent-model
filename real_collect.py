"""Real Spider-train questions labelled per exclusive group by their SQL: none / only(member) / both."""
import sys, json, pickle, collections
sys.path.insert(0,'/home/yuan/research/intent')
import either_both as EB, group_rel as GR
from base_intents import SPIDER, load_database
from canon import column_classes
from vector_index import CACHE
gold={}
for r in json.load(open(SPIDER/'train_spider.json')): gold.setdefault(r['db_id'],[]).append((r['question'],r['query']))
out=[]; cnt=collections.Counter()
for name in EB.group('spider'):
    gs=[g for g in EB.gen(name) if len(g.get('members',[]))>=2]
    if not gs: continue
    db=load_database(name); cls=column_classes(db)
    for q,sql in gold.get(name,[]):
        u=GR.used_columns(sql,db,cls)
        if u is None: continue
        for g in gs:
            hit=[m for m in g['members'] if GR.touches(u,[m],cls)]
            lab='none' if not hit else 'only' if len(hit)==1 else 'both'
            cnt[lab,g['kind']]+=1
            out.append(dict(db=name,q=q,sql=sql,members=g['members'],kind=g['kind'],phrase=g.get('phrase',''),text=GR.group_text(g),label=lab,hit=hit))
pickle.dump(out,open(CACHE/'real_group_labels.pkl','wb'))
print(cnt); print(len({r['db'] for r in out}),'dbs')
import random; random.seed(0)
for r in random.sample([r for r in out if r['label']=='only'],8): print(r['q'],'|',r['members'],'|',r['hit'],'|',r['phrase'])
