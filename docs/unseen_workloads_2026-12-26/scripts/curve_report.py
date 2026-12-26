import glob,os,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
W=os.environ['UNSEEN_WORK']+'/work'; fs=glob.glob(W+'/curve_?.parquet'); r=pd.concat([pd.read_parquet(f) for f in fs]); print(len(fs),'parts, draws',sorted(r.draw.unique()))
def met(d): f=d.p>=.5; a,b=f[d.t].mean(),f[~d.t].mean(); return dict(auc=roc_auc_score(d.t,d.p),recall=a,false_alarm=b,bal=(a+1-b)/2,nfam=d.nfam.mean())
def macro(d): x=d.assign(ok=(d.p>=.5)==d.t).groupby(['fam','t']).ok.mean().groupby('t').mean(); return x.mean()
t=r.groupby(['frac','draw']).apply(lambda d:pd.Series(met(d)|dict(fam_macro=macro(d))),include_groups=False); print(t.groupby('frac').agg(['mean','std']).round(3).to_string())
# family bootstrap: change from quarter of families to all families
fam=r.fam.unique(); rng=np.random.default_rng(0); q=r.assign(ok=(r.p>=.5)==r.t).groupby(['frac','fam','t']).ok.mean().unstack('frac').reset_index()
for a,b in ((.125,1.),(.25,1.),(.5,1.)):
    v=[]
    for _ in range(2000):
        w=q.set_index('fam').loc[rng.choice(fam,len(fam))]; v.append((w[w.t][b].mean()+w[~w.t][b].mean()-w[w.t][a].mean()-w[~w.t][a].mean())/2)
    print(f'family-macro balanced accuracy, {a} -> {b} of families: {np.mean(v):+.3f}, 95% [{np.quantile(v,.025):+.3f}, {np.quantile(v,.975):+.3f}]')
