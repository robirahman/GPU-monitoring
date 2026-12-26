import pathlib
import sys,os,glob; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3])]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import numpy as np, pandas as pd
from classifier.workload_labels import workload_family
W=os.environ['UNSEEN_WORK']+'/work'
w=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(W+'/sp_*.parquet'))+[W+'/trn_windows.parquet']],ignore_index=True)
print('windows',len(w),w.label_source.value_counts().to_dict()); w=w[w.threeway_label.isin(['ml_training','ml_inference','other'])]
def ven(g):
    g=str(g); return 'NVIDIA' if g.startswith('NVIDIA') else 'MI300X' if 'MI300X' in g else 'RX9070' if '9070' in g else 'TPU' if 'TPU' in g else 'Trainium2' if 'Trainium' in g else None
w['vendor']=w.gpu_name.map(ven); print('unknown chip windows dropped',int(w.vendor.isna().sum())); w=w[w.vendor.notna()]
w['job_id']=w.job_id.fillna(w.run_id).astype(str)
w['family']=w.workload_label.map(workload_family)
# at most 24 evenly spaced windows per job, so long or many-accelerator jobs do not dominate
w=w.sort_values(['job_id','window_start','stream_id']); r=w.groupby('job_id').cumcount(); n=w.groupby('job_id').job_id.transform('size'); w=w[(r*24//n)!=((r-1)*24//n)] 
dom=w.groupby('family').threeway_label.agg(lambda s:s.mode().iat[0]); rng=np.random.default_rng(0); fold={}
for c in sorted(dom.unique()):
    f=sorted(dom.index[dom==c]); rng.shuffle(f)
    for i,x in enumerate(f): fold[x]=i%5
w['fold']=w.family.map(fold); w=w.reset_index(drop=True); w.to_parquet(W+'/transfer_windows.parquet',index=False)
t=w.assign(train=w.threeway_label=='ml_training'); print(t.groupby('vendor').agg(windows=('train','size'),jobs=('job_id','nunique'),fams=('family','nunique'),train=('train','mean')).round(2))
print(t.groupby(['vendor','fold']).train.agg(['size','mean']).unstack().round(2).to_string())
for v in ('MI300X','RX9070','TPU','Trainium2'): print(v, t[t.vendor==v].groupby('family').train.agg(['size','mean']).round(2).T.to_dict('list'))
print('families shared with NVIDIA',{v:len(set(t[t.vendor==v].family)&set(t[t.vendor=='NVIDIA'].family)) for v in t.vendor.unique()})
