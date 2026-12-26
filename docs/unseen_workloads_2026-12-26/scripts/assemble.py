import pathlib
import sys,os,glob; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3]),str(pathlib.Path(__file__).resolve().parent)]; sys.argv=['x','0','1','shape']
import numpy as np,pandas as pd,blocks
f,folds,X,y=blocks.data(); cls=np.array(sorted(set(y))); W=os.environ['UNSEEN_WORK']+'/work'
def asm(d_,ks):
    R=[]
    for k in ks:
        b=[np.load(p) for p in sorted(glob.glob(f'{W}/{d_}/{k:02d}_?.npy'))]
        if not b: continue
        P=sum(b)/(100*len(b)); r=f.iloc[folds[k]['test']][['job_id','window_start','family','threeway_label']].copy(); r['prediction']=cls[P.argmax(1)]; r['p_training']=P[:,list(cls).index('ml_training')]; r['trees']=100*len(b); R.append(r)
    return pd.concat(R,ignore_index=True)
s=asm('blk_shape',range(len(folds))); s.to_parquet(W+'/shape_0.parquet',index=False); print('shape rows',len(s),'trees per fold',s.groupby('family').trees.first().value_counts().to_dict())
o=pd.read_parquet('docs/followup_evaluation_2026-10-13/artifacts/mechanism_paired.predictions.parquet'); o=o[o.arm=='full']
if os.path.isdir(W+'/blk_all'):
    a=asm('blk_all',range(len(folds))).merge(o,on=['job_id','window_start'],suffixes=('_new','_oct'))
    print('CHECK all-feature refit (100 trees) vs October saved predictions (300 trees)')
    for k,d in a.groupby('family_new'): print(k,len(d),'corr',round(np.corrcoef(d.p_training_new,d.p_training_oct)[0,1],4),'mean abs diff',round((d.p_training_new-d.p_training_oct).abs().mean(),4),'flag rate new/oct',round((d.p_training_new>=.5).mean(),4),round((d.p_training_oct>=.5).mean(),4))
