import sys, pickle, numpy as np, json
sys.path.insert(0,'/home/yuan/research/intent')
import unified as U
from vector_index import CACHE
seeds=[int(x) for x in sys.argv[1:]] or [0]
R=[pickle.load(open(CACHE/f'group_read_scores_{s}.pkl','rb')) for s in seeds]
def auroc(y,s):
    from scipy.stats import rankdata
    y=np.asarray(y,bool); r=rankdata(s); n1=y.sum(); n0=len(y)-n1
    return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
def met(y,p):
    y=np.asarray(y,bool); p=np.asarray(p,bool); tp=(y&p).sum(); pr=tp/max(p.sum(),1); rc=tp/max(y.sum(),1)
    return (y==p).mean()*100, 200*pr*rc/max(pr+rc,1e-9)/1, pr*100, rc*100
F={s:U.features(s) for s in U.SPLITS}
for s in F: U.add_database_scale(F[s])
def parts(f,g):
    p=np.mean([r[(f['db'],f['q'],U.key(g['members']))] for r in R],0)
    r0=(float(np.sqrt(min(sum(g['pm']),1.0)))+g['rx'])/2
    st=min(1.0,(g['s1']+g['s3'])/2/f['top']); h=U.entropy(np.array(g['e']),np.array(g['xm']),U.TAU)
    return p,r0,st,h
V={'old rule':lambda p,r,s,h: min(r,s,h),
   'max(open,min(r,h))&s':lambda p,r,s,h: min(max(p[2],min(r,h)),s)}
for name,fn in V.items():
    line=f"{name:22s}"
    for s in F:
        y=[f['label'] for f in F[s]]; sc=np.array([max([fn(*parts(f,g)) for g in f['groups']],default=0.) for f in F[s]])
        a,f1,pr,rc=met(y,sc>=.5); line+=f" | {s[:11]} {a:.1f}/{f1:.1f} P{pr:.0f} R{rc:.0f} auc {auroc(y,sc):.3f}"
    print(line,flush=True)
