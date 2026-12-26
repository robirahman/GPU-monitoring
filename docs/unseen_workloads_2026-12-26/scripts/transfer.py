"""Cross-vendor transfer, training vs not training. 5 family-disjoint folds: a test window's workload family is never in training ('unseen'), or may be ('seen', other jobs only).
usage: transfer.py TRAIN_VENDOR"""
import pathlib
import sys,os,time,zlib; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3])]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from classifier.threeway_improved import get_feature_cols
from classifier.multinode_features import stage2_mask_multinode
from classifier.workload_labels import workload_family
W=os.environ['UNSEEN_WORK']+'/work'; src=sys.argv[1]; t0=time.time()
w=pd.read_parquet(W+'/transfer_windows.parquet'); cols=[c for c in get_feature_cols(w) if c not in ('fold',)]
X=w[cols].replace([np.inf,-np.inf],np.nan).to_numpy(np.float32); y=(w.threeway_label=='ml_training').to_numpy(); v=w.vendor.to_numpy(); fold=w.fold.to_numpy(); job=w.job_id.to_numpy()
jf=np.array([zlib.crc32(j.encode())%5 for j in job]); shape=stage2_mask_multinode(cols)
sv=np.where(np.isin(v,['MI300X','RX9070']),'AMD',v)
avail={u:np.isfinite(X[v==u]).mean(0)>=0.8 for u in np.unique(v)}; R=[]
for dst in [u for u in np.unique(v)]:
    both=(avail[src] if src!='AMD' else avail['MI300X']&avail['RX9070'])&avail[dst]
    for fs,mask in (('all',both),('shape',both&shape)):
        c=np.flatnonzero(mask)
        for proto,g in (('unseen',fold),('seen',jf)):
            same=src==dst or (src=='AMD' and dst in('MI300X','RX9070'))
            if proto=='seen' and not same: folds=[(np.flatnonzero(sv==src),np.flatnonzero(v==dst))]
            else: folds=[(np.flatnonzero((sv==src)&(g!=k)),np.flatnonzero((v==dst)&(g==k))) for k in range(5)]
            for tr,te in folds:
                if not len(te) or len(set(y[tr]))<2: continue
                tr=np.random.default_rng(0).choice(tr,min(len(tr),8000),replace=False)
                m=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RandomForestClassifier(100,max_features=0.3,min_samples_leaf=2,class_weight='balanced',n_jobs=1,random_state=0)).fit(X[np.ix_(tr,c)],y[tr])
                R.append(pd.DataFrame(dict(i=te,src=src,dst=dst,features=fs,nfeat=len(c),protocol=proto,p=m.predict_proba(X[np.ix_(te,c)])[:,1])))
        print(src,dst,fs,len(c),round(time.time()-t0),flush=True)
pd.concat(R).to_parquet(f'{W}/transfer_{src}.parquet',index=False)
