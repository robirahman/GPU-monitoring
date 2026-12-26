"""Per-accelerator windows for the cross-vendor table: all non-multi-host jobs plus two accelerators from each multi-host job."""
import pathlib
import sys,os,time; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3]),str(pathlib.Path(__file__).resolve().parent)]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import multiprocessing as mp, numpy as np, pandas as pd, pyarrow.parquet as pq
W=os.environ['UNSEEN_WORK']+'/work'
def work(a):
    i,src,jobs=a
    import classifier.threeway_improved as T, fastfeat; from classifier.window_labels import load_work_events
    T.extract_enhanced_features=fastfeat.extract; sfx='_rest' if src=='rest' else ''
    t=pq.read_table(f'{W}/raw{sfx}.parquet',columns=T.RAW_SIGNALS+['ts','run_id','workload_label','gpu_uuid','gpu_name','hostname','source_path','stream_id','job_id','threeway_label'],filters=[('job_id','in',jobs)]).to_pandas()
    if src=='mn': 
        s=t[['job_id','stream_id']].drop_duplicates().sort_values('stream_id'); s=s.groupby('job_id').sample(n=2,random_state=0,replace=True).drop_duplicates(); t=t[t.stream_id.isin(set(s.stream_id))]
    w=T.sliding_windows(t,30,15,work_events=load_work_events(f'{W}/events{sfx}.parquet',jobs)); 
    if len(w): w['src']=src; w.to_parquet(f'{W}/sp_{i:02d}.parquet',index=False)
    return i,src,len(jobs),len(w)
if __name__=='__main__':
    t0=time.time(); C=[]
    for src,sfx,K in (('rest','_rest',12),('mn','',8)):
        n=pq.read_table(f'{W}/raw{sfx}.parquet',columns=['job_id']).to_pandas().job_id.astype(str).value_counts()
        C+=[(len(C)+k,src,list(n.index[k::K])) for k in range(K)]
    if len(sys.argv)>2: C=[c for c in C if c[1]==sys.argv[2]]
    with mp.Pool(int(sys.argv[1]),maxtasksperchild=1) as p:
        for r in p.imap_unordered(work,C): print(round(time.time()-t0),r,flush=True)
