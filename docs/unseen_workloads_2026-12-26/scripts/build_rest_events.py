"""Everything that is not multi-host, keeping only the columns the per-stream features and labels need."""
import pathlib
import sys, re, time, os
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[3])); os.chdir(pathlib.Path(__file__).resolve().parents[3])
import numpy as np, pandas as pd
import classifier.threeway_improved as T
from classifier.data_sources import accelerator_files
from classifier.multinode_features import assign_stream_and_job_ids
from classifier.window_labels import build_work_index, default_log_paths, job_work_intervals, save_work_events
W=os.environ['UNSEEN_WORK']+'/work'; t0=time.time()
import resource
df=pd.read_parquet(W+'/raw_rest.parquet',columns=['ts','run_id','job_id','workload_label','gpu_name','hostname','source_path','rank','stream_id','threeway_label'])
ev=job_work_intervals(df, build_work_index(default_log_paths(str(T.PROJECT_ROOT)))); save_work_events(ev,W+'/events_rest.parquet'); print('events',len(ev),round(time.time()-t0),'peakGB',round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,1))
print(df.groupby('gpu_name').job_id.nunique().to_dict())
