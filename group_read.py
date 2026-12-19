"""Reading model: (question, group) -> none / named / open, trained only on REAL Spider-train questions.
  named : SQL of the real question uses one or more members of the group
  none  : SQL uses no member
  open  : minimal offline rewrite of a 'named' question (real_rewrite2.py), strong groups only
usage: group_read.py train SEED | score SEED"""
import sys, json, pickle, random, collections, os
import numpy as np, torch, torch.nn as nn
sys.path.insert(0,'/home/yuan/research/intent')
from transformers import AutoModel, AutoTokenizer
import group_rel as GR
from vector_index import CACHE
DEV="cuda"; MODEL=os.environ.get("READ_MODEL",GR.MODEL); TAG=os.environ.get("READ_TAG","")   # READ_TAG names the weight/score files of another encoder
CTX=os.environ.get("READ_CTX","")                   # more input for a word group: "sch" = the columns of its tables, "hint" = what the question names; "val" = a few stored values of each member; "desc" = one offline LLM sentence per member (member_desc.py); "rel" = whether the members hold the same data; join with +
_DB={}
def _db(name):
    if name not in _DB:
        from base_intents import load_database
        try: _DB[name]=load_database(name)
        except Exception: _DB[name]=None
    return _DB[name]
def sch_ctx(db,members,orig=None,cap=12):
    """' ; table T: c1, c2, ...' for every table of the members (at most two tables, cap columns each). orig=(table, column or None,
    synonyms): the AmbiQT-train groups, whose synonymous names are not in the stored schema."""
    if db is None: return ""
    sc=db.schema(); out=[]
    if orig:
        t,c,syn=orig; cols=list(sc.get(t,{}))
        if c: cols=[x for x in cols if x!=c]+list(syn); tabs=[(t,cols)]
        else: tabs=[(s_,cols) for s_ in syn]
    else: tabs=[(t,list(sc.get(t,{}))) for t in dict.fromkeys(m.split(".")[0].lower() for m in members)]
    for t,cols in tabs[:2]:
        if cols: out.append(f"table {t.replace('_',' ')}: "+", ".join(x.replace("_"," ") for x in cols[:cap]))
    return " ; "+" ; ".join(out) if out else ""
def val_ctx(db,members,orig=None,k=3):
    """' ; values: a: v1, v2, v3 | b: ...': a few stored values of every member column (enrichment from the data, no LLM).
    orig as in sch_ctx: synonymous names hold the values of the original column."""
    if db is None or not all("." in m for m in members): return ""
    out=[]
    for m in members:
        col=db.columns.get(f"{orig[0]}.{orig[1]}" if orig and orig[1] else m.lower())
        vs=[str(v).strip()[:20] for v in (col.samples if col is not None else []) if str(v).strip()][:k]
        if vs: out.append(m.split(".")[-1].replace("_"," ")+": "+", ".join(vs))
    return " ; values: "+" | ".join(out) if out else ""
_DESC=None
def desc_ctx(name,members,orig=None,words=15):
    """' ; meaning: a: sentence | b: sentence' from the offline descriptions. orig as in sch_ctx: a synonymous name carries
    the sentence of its original column or table."""
    global _DESC
    if _DESC is None:
        p=CACHE/'member_desc1.json'; _DESC=json.load(open(p)) if p.exists() else {}
    D=_DESC.get(name,{}); out=[]
    for m in members:
        d=D.get((f"{orig[0]}.{orig[1]}" if orig[1] else orig[0]).lower() if orig else m.lower())
        if d: out.append(m.split(".")[-1].replace("_"," ")+": "+" ".join(d.split()[:words]))
    return " ; meaning: "+" | ".join(out) if out else ""
_REL={}
def same_data(db,members,cap=20000):
    """True when the members hold the same data (enrichment from the data, no LLM): columns of one table that are equal in
    every row, or tables with the same content. Such members are two names for one thing."""
    if db is None: return False
    k=(db.path,tuple(members))
    if k in _REL: return _REL[k]
    import sqlite3
    Q=lambda x: '"'+x.replace('"','""')+'"'; r=False
    try:
        con=sqlite3.connect(f"file:{db.path}?mode=ro",uri=True); con.text_factory=lambda b: b.decode("utf-8","replace")
        if all("." in m for m in members):
            tabs={m.split(".")[0].lower() for m in members}
            if len(tabs)==1 and len(members)>=2:
                t=members[0].split(".")[0]; cs=[m.split(".",1)[1] for m in members]
                n,k,ints=con.execute(f"SELECT count(*), count(DISTINCT {Q(cs[0])}), sum(typeof({Q(cs[0])})='integer') FROM {Q(t)}").fetchone()
                diff=" OR ".join(f"{Q(cs[0])} IS NOT {Q(c)}" for c in cs[1:])
                # row numbers of a tiny table are equal by chance (an id and a reference that both count 1, 2, 3): integers that
                # never repeat need 20 rows
                r=k>=2 and not (k==n and ints==n and n<20) and con.execute(f"SELECT 1 FROM {Q(t)} WHERE {diff} LIMIT 1").fetchone() is None
        elif all("." not in m for m in members) and len(members)>=2:
            sig=[]
            for t in members:
                cols=[x[1] for x in con.execute(f"PRAGMA table_info({Q(t)})")]
                sig.append(sorted(tuple(sorted(str(x[0]) for x in con.execute(f"SELECT {Q(c)} FROM {Q(t)} LIMIT {cap}"))) for c in cols))
            r=bool(sig[0]) and len(sig[0][0])>=3 and all(x==sig[0] for x in sig[1:])
        con.close()
    except Exception: r=False
    _REL[k]=r; return r
def rel_ctx(db,members,orig=None):
    """' ; data: same' or ' ; data: different'. orig as in sch_ctx: synonymous names of one element hold the same data."""
    return " ; data: same" if orig or same_data(db,members) else " ; data: different"
def hint_ctx(db,members,q):
    """' ; question names: a, b' and ' ; question has a value of: a': string evidence given to the model as text."""
    import amb_score as A_, evidence as EV_
    nm=A_.mention(q,members); t=""
    val=EV_.value_evidence(q,members,db) if db is not None and all("." in m for m in members) else [0]*len(members)
    show=lambda idx: ", ".join(members[i].split(".")[-1].replace("_"," ") for i in idx)
    if any(nm): t+=" ; question names: "+show([i for i,v in enumerate(nm) if v])
    if any(val): t+=" ; question has a value of: "+show([i for i,v in enumerate(val) if v])
    return t
def gtext(members,kind,phrase,rng=None,db=None,q=None,orig=None):
    names=[m.replace("_"," ").replace("."," . ") for m in members]
    if rng: names=rng.sample(names,len(names))
    t=f"{kind}: "+" | ".join(names)
    if "rel" in CTX and db is not None: t+=rel_ctx(_db(db),members,orig)      # right after the members, never cut by the length limit
    if phrase and (rng is None or rng.random()<.5): t+=f" ; words: {phrase}"
    if CTX and db is not None:
        d=_db(db)
        if "hint" in CTX and q is not None: t+=hint_ctx(d,members,q)
        if "sch" in CTX: t+=sch_ctx(d,members,orig)
        if "val" in CTX: t+=val_ctx(d,members,orig)
        if "desc" in CTX: t+=desc_ctx(db,members,orig)
    return t
def data(seed):
    rng=random.Random(seed)
    rows=pickle.load(open(CACHE/'real_group_labels.pkl','rb'))
    rw=[x for x in pickle.load(open(CACHE/'real_rewrites_strong.pkl','rb')).values()
        if x['vague'] and x.get('by') and x['vague'].strip().lower()!=x['q'].strip().lower()]
    out=[]
    if seed>=40:                                       # strong groups carry their extended word list, as at inference
        import phrases_more as PM
        _ext={}
        def more(db,members,ph):
            if db not in _ext: _ext[db]=PM.extended(db)
            extra=[w for w in _ext[db].get("|".join(sorted(members)),[]) if w.lower() not in ph.lower()]
            return ' / '.join([p for p in [ph] if p]+extra)
    else:
        more=lambda db,members,ph: ph
    VAR=20<=seed<40 or os.environ.get('REWRITE_VAR')=='1'   # REWRITE_VAR=1: two more stored LLM rewrites per question as 'open' rows
    var=pickle.load(open(CACHE/'real_rewrites_var.pkl','rb')) if VAR else {}
    EMPTY={'thing','things','thingies','thingy','ones','one','entries','entry','stuff','items','item','it','null','none','this','that','those','these','something','whatever','info','information','details','data'}
    def drop(ph,by):
        """the phrase list without the expression the question itself uses (no string matching to learn)"""
        b=str(by).lower().strip()
        return ' / '.join(p for p in ph.split(' / ') if not (b and (b in p.lower() or p.lower().strip() in b)))
    for x in rw:
        ph=x['phrase'].split(' / ',1)[1] if ' / ' in x['phrase'] else x['phrase']
        vs=[(x['vague'],x['by'])]
        if VAR:
            k=(x['db'],x['q'],"|".join(sorted(x['members'])))
            vs+=[(v['vague'],v['by']) for v in var.get(k,[])[:2]
                 if v['vague'].strip().lower()!=x['q'].strip().lower() and v['by'] and not (set(v['by'].lower().replace('"','').split())<=EMPTY)]
        for vq,by in vs:
            out.append((vq,gtext(x['members'],x['kind'],drop(ph,by) if 20<=seed<30 else more(x['db'],x['members'],ph),rng,db=x['db'],q=vq),2))
        out.append((x['q'],gtext(x['members'],x['kind'],more(x['db'],x['members'],ph),rng,db=x['db'],q=x['q']),1))
    n=len(rw)
    named=[r for r in rows if r['label']!='none']; none=[r for r in rows if r['label']=='none']
    if TAB_FROM: none=[r for r in none if not (r['kind']=='tables' and from_tables(r.get('sql') or '')&{m.lower() for m in r['members']})]
    for r in rng.sample(named,min(len(named),3*n)): out.append((r['q'],gtext(r['members'],r['kind'],more(r['db'],r['members'],r['phrase']),rng,db=r['db'],q=r['q']),1))
    for r in rng.sample(none,min(len(none),5*n)): out.append((r['q'],gtext(r['members'],r['kind'],more(r['db'],r['members'],r['phrase']),rng,db=r['db'],q=r['q']),0))
    # an open question shown with a different group of the same database is 'none' for that group
    by=collections.defaultdict(list)
    for r in rows: by[r['db']].append(r)
    seen=set()
    for x in rw:
        c=[r for r in by[x['db']] if not (set(r['members'])&set(x['members'])) and not ({m.split('.')[0] for m in r['members']}&{m.split('.')[0] for m in x['members']})]
        if c:
            r=rng.choice(c); out.append((x['vague'],gtext(r['members'],r['kind'],more(r['db'],r['members'],r['phrase']),rng,db=r['db'],q=x['vague']),0))
    if seed>=10: out+=duplicates(rng)
    if os.environ.get("READ_EXTRA"):                   # extra (question, text, label) rows, e.g. trigger data
        extra=json.load(open(os.environ["READ_EXTRA"])); out+=[tuple(x) for x in extra]*int(os.environ.get("READ_EXTRA_X","1"))
        print('extra rows',len(extra),'x',os.environ.get("READ_EXTRA_X","1"),flush=True)
    rng.shuffle(out); return out
def from_tables(sql):
    """Tables a query reads (FROM / JOIN), lower case. A query that only counts rows names no column but still uses its table."""
    import re
    return {t.lower() for t in re.findall(r'\b(?:from|join)\s+([A-Za-z_]\w*)',sql,flags=re.I)}
TAB_FROM=os.environ.get("TAB_FROM")=="1"              # table groups: a question is a 'none' row only if its query does not read the table
HARD=int(os.environ.get("DUP_HARD","0"))               # per duplicate-type row, this many more Unrelated rows from questions on the same table
def duplicates(rng,cap=6):
    """Duplicate-type groups (AmbiQT TRAIN split, Spider-train databases): one column or table is known
    under two synonymous names; a real question that uses it is 'open', one that does not is 'none'."""
    from base_intents import SPIDER, load_database
    from canon import column_classes
    rows=json.load(open(CACHE/'ambiqt_train_rows.json')); rng.shuffle(rows)
    gold=collections.defaultdict(list)
    for r in json.load(open(SPIDER/'train_spider.json')): gold[r['db_id']].append((r['question'],r['query']))
    used={}; per=collections.Counter(); out=[]
    for r in rows:
        k=(r['db'],r['table'],r['column'])
        if per[k]>=cap: continue
        per[k]+=1
        if r['db'] not in used:
            try:
                db=load_database(r['db']); cls=column_classes(db)
                used[r['db']]=[(q,GR.used_columns(sql,db,cls),from_tables(sql)) for q,sql in gold[r['db']]]
            except Exception: used[r['db']]=[]
        t=r['table'].lower(); c=(r['column'] or '').lower()
        mem=[f"{t}.{s}" for s in r['syn']] if r['kind']=='columns' else list(r['syn'])
        ph=(r['column'] or r['table']).replace('_',' ')
        OR=(t,c or None,[x.lower() for x in r['syn']])
        out.append((r['q'],gtext(mem,r['kind'],ph,rng,db=r['db'],q=r['q'],orig=OR),2))
        if os.environ.get("DUP_STATED")=="1":              # the same question with the name replaced by one synonym states a reading
            import re
            m=re.search(r'\b'+re.escape(ph)+r'(?=(s|es)?\b)',r['q'],flags=re.I)
            if m: sq=r['q'][:m.start()]+rng.choice(r['syn']).replace('_',' ')+r['q'][m.end():]; out.append((sq,gtext(mem,r['kind'],ph,rng,db=r['db'],q=sq,orig=OR),1))
        if r['kind']=='columns': neg=[q for q,u,_ in used[r['db']] if u is not None and f"{t}.{c}" not in {x.lower() for x in u}]
        if os.environ.get("DUP_SPLIT")=="1" and r['kind']=='columns' and per[k]<=2:   # the same column stored in a table and in its side table
            two=[f"{t}.{c}",f"{t}_{c}.{c}"]; rng.shuffle(two)
            for tx in (f'E any: "{ph}" in several tables ; readings: '+" | ".join(two), gtext(two,'columns',ph,rng)):
                out.append((r['q'],tx,2))
                if neg: out.append((rng.choice(neg),tx,0))
        else: neg=[q for q,u,ft in used[r['db']] if u is not None and t not in {x.lower().split('.')[0] for x in u} and not (TAB_FROM and t in ft)]
        if neg: nq=rng.choice(neg); out.append((nq,gtext(mem,r['kind'],ph,rng,db=r['db'],q=nq,orig=OR),0))
        if HARD and r['kind']=='columns':              # questions that read the same table and not this column: the hard Unrelated rows
            hard=[q for q,u,_ in used[r['db']] if u is not None and f"{t}.{c}" not in {x.lower() for x in u} and t in {x.lower().split('.')[0] for x in u}]
            for nq in rng.sample(hard,min(HARD,len(hard))): out.append((nq,gtext(mem,r['kind'],ph,rng,db=r['db'],q=nq,orig=OR),0))
    print('duplicate-type pairs',collections.Counter(y for _,_,y in out),flush=True)
    return out
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.enc=AutoModel.from_pretrained(MODEL); s.head=nn.Linear(s.enc.config.hidden_size,3)
    def forward(s,**b): return s.head(s.enc(**b).last_hidden_state[:,0])
def train(seed,epochs=4,bs=32,lr=float(os.environ.get("READ_LR","2e-5"))):
    torch.manual_seed(seed); d=data(seed)
    print(len(d),'pairs',collections.Counter(y for _,_,y in d),flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL); net=Net().to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01); steps=epochs*(len(d)//bs)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=steps,pct_start=.1,anneal_strategy="linear")
    rng=random.Random(seed)
    for ep in range(epochs):
        rng.shuffle(d); net.train(); tot=0
        for i in range(0,len(d)-bs+1,bs):
            b=d[i:i+bs]
            enc=tok([q for q,_,_ in b],[t for _,t,_ in b],truncation=True,max_length=128,padding=True,return_tensors="pt").to(DEV)
            with torch.autocast("cuda",dtype=torch.bfloat16): lg=net(**enc)
            loss=nn.functional.cross_entropy(lg.float(),torch.tensor([y for _,_,y in b],device=DEV))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); sch.step(); tot+=loss.item()
        print(f"epoch {ep} loss {tot/(len(d)//bs):.3f}",flush=True)
    torch.save(net.state_dict(),CACHE/f"group_read_{TAG}{seed}.pt")
@torch.no_grad()
def score_pairs(items,seed):
    """P(none, named, open) for (question, group text) pairs with the weights of one seed."""
    tok=AutoTokenizer.from_pretrained(MODEL); net=Net().to(DEV); net.load_state_dict(torch.load(CACHE/f"group_read_{TAG}{seed}.pt")); net.eval()
    order=np.argsort([len(q)+len(t) for q,t in items]); out=np.zeros((len(items),3),dtype=np.float32)
    for i in range(0,len(items),256):
        idx=order[i:i+256]
        enc=tok([items[j][0] for j in idx],[items[j][1] for j in idx],truncation=True,max_length=128,padding=True,return_tensors="pt").to(DEV)
        with torch.autocast("cuda",dtype=torch.bfloat16): out[idx]=torch.softmax(net(**enc).float(),-1).cpu().numpy()
    return out
@torch.no_grad()
def score(seed):
    import groups as G, unified as U
    items,keys,gs,seen=[],[],{},set()
    for s in U.SPLITS:
        for r in U.SPLITS[s]():
            n=r["db"]
            if n not in gs: gs[n]=[(GR.key(g["members"]),GR.group_text(g)) for g in G.space(n)]
            for k,t in gs[n]:
                if (n,r["q"],k) not in seen: seen.add((n,r["q"],k)); items.append((r["q"],t)); keys.append((n,r["q"],k))
    tok=AutoTokenizer.from_pretrained(MODEL); net=Net().to(DEV); net.load_state_dict(torch.load(CACHE/f"group_read_{TAG}{seed}.pt")); net.eval()
    order=np.argsort([len(q)+len(t) for q,t in items]); out=np.zeros((len(items),3),dtype=np.float32)
    for i in range(0,len(items),256):
        idx=order[i:i+256]
        enc=tok([items[j][0] for j in idx],[items[j][1] for j in idx],truncation=True,max_length=128,padding=True,return_tensors="pt").to(DEV)
        with torch.autocast("cuda",dtype=torch.bfloat16): out[idx]=torch.softmax(net(**enc).float(),-1).cpu().numpy()
    pickle.dump(dict(zip(keys,out)),open(CACHE/f"group_read_scores_{TAG}{seed}.pkl","wb")); print(len(items),'pairs scored')
if __name__=="__main__":
    (train if sys.argv[1]=="train" else score)(int(sys.argv[2]))
