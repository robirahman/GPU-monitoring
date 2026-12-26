import pathlib
import os,numpy as np,pandas as pd
os.chdir(pathlib.Path(__file__).resolve().parents[3]); W=os.environ['UNSEEN_WORK']+'/work'; K=['job_id','window_start']
o=pd.read_parquet('docs/followup_evaluation_2026-10-13/artifacts/mechanism_paired.predictions.parquet'); o=o[o.arm=='full']
m=o.merge(pd.read_parquet(W+'/shape_0.parquet')[K+['p_training']],on=K,suffixes=('','_s')); m['t']=m.truth=='ml_training'
P=pd.DataFrame({'all':m.p_training,'shape':m.p_training_s,'average':(m.p_training+m.p_training_s)/2,'both':np.minimum(m.p_training,m.p_training_s)})
t=m.t.to_numpy(); ben=(~m.t.groupby(m.job_id).transform('any')).to_numpy(); job=m.job_id.to_numpy(); fam=m.family.to_numpy()
def rec(ix,p,q): a=p[ix]; tt=t[ix]; return (a[tt]>np.quantile(a[~tt],1-q)).mean()
g=[np.flatnonzero(fam==f) for f in np.unique(fam)]; rng=np.random.default_rng(1); B=[np.concatenate([g[j] for j in rng.integers(0,len(g),len(g))]) for _ in range(500)]; full=np.arange(len(m))
for q in (.1,.05,.02,.01):
    base=P['all'].to_numpy(); b0=[rec(ix,base,q) for ix in B]; print(f'window false-alarm rate {q:.0%}: all {rec(full,base,q):.3f}',end='')
    for k in ('shape','average','both'):
        p=P[k].to_numpy(); d=np.array([rec(ix,p,q) for ix in B])-b0; print(f' | {k} {rec(full,p,q):.3f} diff CI [{np.quantile(d,.025):+.3f},{np.quantile(d,.975):+.3f}] P(better) {np.mean(d>0):.2f}',end='')
    print()
print('\nmatched on benign-JOB false alarms: share of training jobs caught (any window) / window recall')
tj=pd.unique(job[~ben])
for tgt in (.10,.05):
    r={}
    for k in P:
        p=P[k].to_numpy(); mx=pd.Series(p[ben]).groupby(job[ben]).max(); th=np.sort(mx.to_numpy())[::-1][int(tgt*len(mx))]; f=p>th
        r[k]=(round(pd.Series(f[~ben&t]).groupby(job[~ben&t]).any().mean(),3),round(f[t].mean(),3))
    print(tgt,r)
f=(P['both']>=.5).to_numpy(); d=pd.DataFrame(dict(fam=fam,t=t,f=f,a=(P['all']>=.5)))
print('\nboth>=0.5 by family, recall'); print(d[d.t].groupby('fam')[['a','f']].mean().round(2).sort_values('f').head(9).T.to_string()); print('false alarms'); print(d[~d.t].groupby('fam')[['a','f']].mean().round(3).sort_values('f',ascending=False).head(6).T.to_string())
