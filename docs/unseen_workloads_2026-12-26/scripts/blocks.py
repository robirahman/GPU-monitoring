"""Shape-only holdout, exact 300-tree forest computed in tree blocks. blocks.py WORKER NWORKERS"""
import pathlib
import sys,os,time; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3])]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble._forest import _generate_sample_indices
from sklearn.impute import SimpleImputer
SEEDS=(lambda r:[r.randint(np.iinfo(np.int32).max) for _ in range(300)])(np.random.RandomState(0))
def block(Xtr,ytr,Xte,k,lo,hi):
    P=np.zeros((len(Xte),k))
    for s in SEEDS[lo:hi]:
        w=np.bincount(_generate_sample_indices(s,len(Xtr),len(Xtr)),minlength=len(Xtr)).astype(float)
        P+=DecisionTreeClassifier(max_features=0.3,min_samples_leaf=2,random_state=s).fit(Xtr,ytr,sample_weight=w,check_input=False).predict_proba(Xte)
    return P
def data(shape=True):
    from classifier.rebuttal_analysis.multinode_family_holdout import load_multinode
    from classifier.rebuttal_analysis.paired_family_lofo import fold_plan
    from classifier.threeway_improved import get_feature_cols
    from classifier.multinode_features import stage2_mask_multinode
    f=load_multinode(os.environ['UNSEEN_WORK']+'/work/windows.parquet').sort_values(['job_id','window_start']).reset_index(drop=True); f,folds=fold_plan(f)
    c=np.asarray(get_feature_cols(f)); c=c[stage2_mask_multinode(c)] if shape else c
    return f,folds,f[list(c)].replace([np.inf,-np.inf],np.nan).to_numpy(np.float32),f.threeway_label.astype(str).to_numpy()
if __name__=='__main__':
    if sys.argv[1]=='test':
        f,folds,X,y=data(); d=folds[5]; tr,te=d['train'][::12],d['test']; im=SimpleImputer(strategy='median',keep_empty_features=True).fit(X[tr]); A,B=im.transform(X[tr]).astype(np.float32),im.transform(X[te]).astype(np.float32); C,yy=np.unique(y[tr],return_inverse=True)
        rf=RandomForestClassifier(30,max_features=0.3,min_samples_leaf=2,random_state=0).fit(A,y[tr]).predict_proba(B); mine=(block(A,yy.astype(float),B,len(C),0,12)+block(A,yy.astype(float),B,len(C),12,30))/30
        print('block equals sklearn forest: max diff',np.abs(rf-mine).max(),flush=True); tr=d['train']; A=im.transform(X[tr]).astype(np.float32); C,yy=np.unique(y[tr],return_inverse=True); t=time.time(); block(A,yy.astype(float),B,3,0,2); print('full-size seconds per tree',(time.time()-t)/2); sys.exit()
    w,n=int(sys.argv[1]),int(sys.argv[2]); f,folds,X,y=data(shape=sys.argv[3]=='shape'); O=os.environ['UNSEEN_WORK']+'/work/blk_'+sys.argv[3]; os.makedirs(O,exist_ok=True); cls=np.array(sorted(set(y)))
    units=[(b,k) for b in range(3) for k in range(len(folds))]
    if len(sys.argv)>4: units=[(0,k) for k,d in enumerate(folds) if d['family'] in sys.argv[4].split(',')]
    for b,k in units:
        o=f'{O}/{k:02d}_{b}.npy'
        try: os.close(os.open(o+'.lock',os.O_CREAT|os.O_EXCL))  # one worker per unit
        except FileExistsError: continue
        t=time.time(); d=folds[k]; im=SimpleImputer(strategy='median',keep_empty_features=True).fit(X[d['train']]); yy=np.searchsorted(cls,y[d['train']]).astype(float); assert len(set(yy))==3
        np.save(o,block(im.transform(X[d['train']]).astype(np.float32),yy,im.transform(X[d['test']]).astype(np.float32),3,100*b,100*b+100)); print(b,k,d['family'],round(time.time()-t),flush=True)
