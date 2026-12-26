"""Raw multi-node frame: same code path as scripts/build_mn_window_cache.py, restricted to multi-host scopes."""
import pathlib
import sys, re, time, os
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[3])); os.chdir(pathlib.Path(__file__).resolve().parents[3])
import numpy as np
import classifier.threeway_improved as T
from classifier.data_sources import filename_workload_label, accelerator_files
from classifier.multinode_features import attach_nic_sidecar, normalize_comm_columns, assign_stream_and_job_ids
from classifier.window_labels import build_work_index, default_log_paths, job_work_intervals, save_work_events
W=os.environ['UNSEEN_WORK']+'/work'; t0=time.time()
pat=re.compile(r'^(?:smoke_)?(s16|tpuT16|tpuTMS\d*)_',re.I)
files=[p for p in accelerator_files(T.PROJECT_ROOT) if pat.match(p.name)]
print('files',len(files)); T.accelerator_files=lambda root: files
df=T.load_all_data(); print(len(df), round(time.time()-t0))
df=normalize_comm_columns(attach_nic_sidecar(df)); df=assign_stream_and_job_ids(df); print('ids',df.job_id.nunique(), round(time.time()-t0))
ev=job_work_intervals(df, build_work_index(default_log_paths(str(T.PROJECT_ROOT)))); save_work_events(ev, W+'/events.parquet'); print('events',len(ev), round(time.time()-t0))
for c in df.columns:
    if c!='ts' and df[c].dtype==np.float64: df[c]=df[c].astype(np.float32)
df['job_id']=df.job_id.astype(str); df.to_parquet(W+'/raw.parquet',index=False); print('done',round(time.time()-t0))
