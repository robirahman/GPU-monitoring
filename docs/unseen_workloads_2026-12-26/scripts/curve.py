"""Does training on more workload families help on unseen ones? NVIDIA per-accelerator windows, equal training volume. curve.py PART"""
import pathlib
import sys,os; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3])]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from classifier.threeway_improved import get_feature_cols
W=os.environ['UNSEEN_WORK']+'/work'; w=pd.read_parquet(W+'/transfer_windows.parquet'); w=w[w.vendor=='NVIDIA'].reset_index(drop=True)
c=[c for c in get_feature_cols(w) if c!='fold']; X=w[c].replace([np.inf,-np.inf],np.nan).to_numpy(np.float32); c=np.isfinite(X).mean(0)>=.8; X=X[:,c]; y=(w.threeway_label=='ml_training').to_numpy(); fam=w.family.to_numpy(); fold=w.fold.to_numpy()
dom=pd.Series(y).groupby(fam).mean()>=.5; part=int(sys.argv[1]); R=[]
for draw in range(part,6,3):
    for k in range(5):
        pool=np.unique(fam[fold!=k]); rng=np.random.default_rng(100*draw+k); T=rng.permutation([f for f in pool if dom[f]]); N=rng.permutation([f for f in pool if not dom[f]]); te=np.flatnonzero(fold==k)
        for frac in (.125,.25,.5,1.):
            use=set(T[:max(2,round(len(T)*frac))])|set(N[:max(2,round(len(N)*frac))]); idx=np.flatnonzero(np.isin(fam,list(use)))
            # 2,500 windows whatever the family count, families weighted equally
            p=1/pd.Series(fam[idx]).map(pd.Series(fam[idx]).value_counts()).to_numpy(); tr=rng.choice(idx,2500,replace=True,p=p/p.sum())
            m=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),RandomForestClassifier(100,max_features=.3,min_samples_leaf=2,class_weight='balanced',random_state=0)).fit(X[tr],y[tr])
            R.append(pd.DataFrame(dict(i=te,fam=fam[te],t=y[te],p=m.predict_proba(X[te])[:,1],draw=draw,fold=k,frac=frac,nfam=len(use))))
    print('draw',draw,flush=True)
pd.concat(R).to_parquet(f'{W}/curve_{part}.parquet',index=False)
