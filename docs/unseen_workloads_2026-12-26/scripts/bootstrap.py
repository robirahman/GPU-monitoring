import pathlib
import sys,os; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3])]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
W=os.environ['UNSEEN_WORK']+'/work'; K=['job_id','window_start']
o=pd.read_parquet('docs/followup_evaluation_2026-10-13/artifacts/mechanism_paired.predictions.parquet'); o=o[o.arm=='full']
m=o.merge(pd.read_parquet(W+'/shape_0.parquet')[K+['p_training']],on=K,suffixes=('','_s')); m['t']=m.truth=='ml_training'
P={'all':m.p_training,'shape':m.p_training_s,'average':(m.p_training+m.p_training_s)/2,'both must fire':np.minimum(m.p_training,m.p_training_s)}
def met(d,p):
    f=p>=.5; ben=~d.t.groupby(d.job_id).transform('any'); return dict(recall=f[d.t].mean(),win_fpr=f[~d.t].mean(),job_fpr=f[ben].groupby(d.job_id[ben]).any().mean(),auc=roc_auc_score(d.t,p),recall_at_5pct=(p[d.t]>np.quantile(p[~d.t],.95)).mean())
print(pd.DataFrame({k:met(m,p) for k,p in P.items()}).round(3).to_string())
g=[x.index.to_numpy() for _,x in m.groupby('family')]; rng=np.random.default_rng(0); D={k:[] for k in P if k!='all'}
for _ in range(400):
    ix=np.concatenate([g[j] for j in rng.integers(0,len(g),len(g))]); d=m.iloc[ix].reset_index(drop=True)
    if d.t.nunique()<2: continue
    b=met(d,P['all'].iloc[ix].reset_index(drop=True))
    for k in D: a=met(d,P[k].iloc[ix].reset_index(drop=True)); D[k].append({q:a[q]-b[q] for q in a})
for k in D: print(k,'minus all, 95% family bootstrap',{q:np.quantile([x[q] for x in D[k]],[.025,.975]).round(3).tolist() for q in D[k][0]})
