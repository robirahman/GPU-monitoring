import pathlib
import sys,os,time; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3]),str(pathlib.Path(__file__).resolve().parent)]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import multiprocessing as mp, numpy as np, pandas as pd, pyarrow.parquet as pq
W=os.environ['UNSEEN_WORK']+'/work'
def work(a):
    i,jobs=a
    import classifier.multinode_features as M, fastfeat; from classifier.window_labels import load_work_events
    fastfeat.patch(); t=pq.read_table(W+'/raw.parquet',filters=[('job_id','in',jobs)]).to_pandas()
    w=M.sliding_windows_multinode(t,30,15,work_events=load_work_events(W+'/events.parquet',jobs)); w.to_parquet(f'{W}/part_{i:02d}.parquet',index=False); return i,len(jobs),len(w)
if __name__=='__main__':
    t0=time.time(); p=pd.read_parquet('docs/followup_evaluation_2026-10-13/artifacts/mechanism_paired.predictions.parquet'); p=p[p.arm=='full']
    size=p.groupby('job_id').size().sort_values(ascending=False); K=15
    chunks=[(i,list(size.index[i::K])) for i in range(K)]
    with mp.Pool(int(sys.argv[1]),maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(work,chunks): print(round(time.time()-t0),r,flush=True)
    from classifier.threeway_improved import workload_group
    w=pd.concat([pd.read_parquet(f'{W}/part_{i:02d}.parquet') for i in range(K)],ignore_index=True); w['job_id']=w.run_id; w['grp']=workload_group(w.workload_label.values)
    w.to_parquet(W+'/windows.parquet',index=False)
    m=p.merge(w[['job_id','window_start','threeway_label','label_source','gpu_name']],on=['job_id','window_start'],how='left')
    print('built',len(w),'october rows',len(p),'found',int(m.threeway_label.notna().sum()),'same truth',int((m.truth==m.threeway_label).sum()),round(time.time()-t0),flush=True)
