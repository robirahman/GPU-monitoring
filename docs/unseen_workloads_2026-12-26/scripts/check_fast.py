import pathlib
import sys,os,time; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3]),str(pathlib.Path(__file__).resolve().parent)]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import numpy as np, pandas as pd, pyarrow.parquet as pq
import classifier.multinode_features as M, fastfeat
from classifier.window_labels import load_work_events
W=os.environ['UNSEEN_WORK']+'/work'; part=int(sys.argv[1])
j=pq.read_table(W+'/raw.parquet',columns=['job_id','gpu_name']).to_pandas().drop_duplicates('job_id').sort_values(['gpu_name','job_id'])
pick=j.groupby('gpu_name').sample(4,random_state=1,replace=True).drop_duplicates('job_id').job_id.tolist()[part::4]
t=pq.read_table(W+'/raw.parquet',filters=[('job_id','in',pick)]).to_pandas(); s=t.groupby('job_id').ts.transform('min'); t=t[(t.ts>=s+60)&(t.ts<s+150)]
ev=load_work_events(W+'/events.parquet',pick)
a=time.time(); o=M.sliding_windows_multinode(t,30,15,work_events=ev); b=time.time(); fastfeat.patch(); f=M.sliding_windows_multinode(t,30,15,work_events=ev); c=time.time()
assert list(o.columns)==list(f.columns) and len(o)==len(f), (set(o)^set(f),len(o),len(f))
n=o.select_dtypes('number').columns; A,B=o[n].to_numpy(float),f[n].to_numpy(float)
with np.errstate(all='ignore'): bad=~((np.isnan(A)&np.isnan(B))|(A==B)|(np.abs(A-B)<=1e-4*np.maximum(np.abs(A),np.abs(B))+1e-6))
rest=[c for c in o if c not in n]; same=all((o[c].astype(str)==f[c].astype(str)).all() for c in rest)
print(f"part {part}: jobs {o.job_id.nunique()} gpus {o.gpu_name.unique()} windows {len(o)} cells {A.size} mismatched {bad.sum()} text_same {same} old {b-a:.1f}s new {c-b:.1f}s")
if bad.any(): 
    k=pd.Series(bad.sum(0),n); print(k[k>0].sort_values(ascending=False).head(12).to_dict()); i,jx=np.argwhere(bad)[0]; print(n[jx],A[i,jx],B[i,jx])
