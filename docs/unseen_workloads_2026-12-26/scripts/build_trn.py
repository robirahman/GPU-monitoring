import pathlib
import sys,os,glob; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3]),str(pathlib.Path(__file__).resolve().parent)]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import pandas as pd, numpy as np, classifier.threeway_improved as T, fastfeat
T.extract_enhanced_features=fastfeat.extract; A=[]
for f in sorted(glob.glob(os.environ['UNSEEN_WORK']+'/trn/data/trainium/*.parquet')):
    d=T._normalize_columns(pd.read_parquet(f)); b=os.path.basename(f); l=b.split('_AWS')[0]
    d=d[T.RAW_SIGNALS+['ts']].astype(float); d['workload_label']=l.replace('trnT4_','tpuT16_') if l.startswith('trnT4') else l
    d['run_id']=d['job_id']=d['stream_id']='trn_'+b.split('_')[-3]; d['gpu_uuid']='0'; d['hostname']='trn'; d['gpu_name']='AWS Trainium2'
    # truth from run logs: satfiller_only logged zero training steps
    d['threeway_label']='other' if 'satfiller_only' in l else T.threeway_label(l) if hasattr(T,'threeway_label') else None; A.append(d)
d=pd.concat(A,ignore_index=True); w=T.sliding_windows(d,30,15,work_events=None); w['src']='trn'; w['label_source']='runlog'
w.to_parquet(os.environ['UNSEEN_WORK']+'/work/trn_windows.parquet',index=False); print(len(w), w.groupby(['workload_label','threeway_label']).size().to_string()); print(w[T.get_feature_cols(w)].notna().mean().gt(.8).sum(),'usable features')
