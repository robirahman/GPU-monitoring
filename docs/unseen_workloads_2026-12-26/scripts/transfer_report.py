import os,glob,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
W=os.environ['UNSEEN_WORK']+'/work'; w=pd.read_parquet(W+'/transfer_windows.parquet',columns=['job_id','family','threeway_label','vendor','kind'] if False else ['job_id','family','threeway_label','vendor'])
r=pd.concat([pd.read_parquet(f) for f in glob.glob(W+'/transfer_*.parquet') if 'windows' not in f]); r=r.join(w,on='i'); assert (r.dst==r.vendor).all(); r['t']=r.threeway_label=='ml_training'
rng=np.random.default_rng(0)
def auc(d): return roc_auc_score(d.t,d.p) if d.t.nunique()==2 else np.nan
def boot(d,B=200):
    g=[x for _,x in d.groupby('family')]; o=[]
    for _ in range(B):
        s=pd.concat([g[j] for j in rng.integers(0,len(g),len(g))]); o.append(auc(s))
    return np.nanquantile(o,[.025,.975]).round(2) if len(g)>3 else [np.nan]*2
rows=[]
for k,d in r.groupby(['src','dst','features','protocol']):
    f=d.p>=.5; same=k[0]==k[1] or (k[0]=='AMD' and k[1] in('MI300X','RX9070'))
    if k[3]=='seen' and k[2]=='shape' and False: continue
    rows.append(dict(zip(['train','test','features','workloads'],k))|dict(nfeat=d.nfeat.iloc[0],windows=len(d),train_windows=int(d.t.sum()),train_fams=d[d.t].family.nunique(),jobs=d.job_id.nunique(),auc=round(auc(d),3),lo=(b:=boot(d))[0],hi=b[1],recall=round(f[d.t].mean(),3),false_alarm=round(f[~d.t].mean(),3),bal_acc=round((f[d.t].mean()+1-f[~d.t].mean())/2,3)))
t=pd.DataFrame(rows); t.to_csv(W+'/transfer_table.csv',index=False); print(t.to_string())
