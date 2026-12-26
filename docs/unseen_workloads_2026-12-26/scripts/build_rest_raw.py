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
KEEP=set(T.RAW_SIGNALS)|{'ts','run_id','workload_label','gpu_uuid','gpu_name','hostname','node_rank','rank','expected_ranks','world_size','source_path','workload_status','exit_code'}
orig=T._normalize_columns
def lean(df):
    df=orig(df); df=df[[c for c in df if c in KEEP]].copy()
    for c in df:
        if c!='ts' and pd.api.types.is_float_dtype(df[c]): df[c]=df[c].astype(np.float32)
    return df
T._normalize_columns=lean
pat=re.compile(r'^(?:smoke_)?(s16|tpuT16|tpuTMS\d*)_',re.I)
files=[p for p in accelerator_files(T.PROJECT_ROOT) if not pat.match(p.name)]; T.accelerator_files=lambda root: files
df=T.load_all_data(); print('rows',len(df),round(time.time()-t0),flush=True)
import resource,gc
peak=lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,1)
print('loaded peakGB',peak(),flush=True)
df=assign_stream_and_job_ids(df); print('ids peakGB',peak(),flush=True)
df['job_id']=df.job_id.astype(str)
import pyarrow as pa, pyarrow.parquet as pq
pq.write_table(pa.Table.from_pandas(df,preserve_index=False),W+'/raw_rest.parquet'); print('done jobs',df.job_id.nunique(),round(time.time()-t0),'peakGB',peak())
