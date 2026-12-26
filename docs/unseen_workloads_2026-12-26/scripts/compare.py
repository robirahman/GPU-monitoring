"""Shape-only vs all-features on identical windows (October 13 mechanism holdout). All-features = October's saved predictions."""
import pathlib
import sys,os,json; sys.path[:0]=[str(pathlib.Path(__file__).resolve().parents[3])]; os.chdir(pathlib.Path(__file__).resolve().parents[3])
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from classifier.operational_metrics import operational_metrics
W=os.environ['UNSEEN_WORK']+'/work'; K=['job_id','window_start']
o=pd.read_parquet('docs/followup_evaluation_2026-10-13/artifacts/mechanism_paired.predictions.parquet'); o=o[o.arm=='full']
import glob; s=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(W+'/shape_*.parquet'))],ignore_index=True)
m=o.merge(s[K+['prediction','p_training','threeway_label']],on=K,suffixes=('_all','_shape'),validate='1:1'); assert len(m)==len(o)==len(s), (len(m),len(o),len(s)); assert (m.truth==m.threeway_label).all()
T=m.truth.eq('ml_training'); out={}
def summ(d,a,th=.5):
    t=d.truth.eq('ml_training'); f=d['p_training_'+a]>=th; op=operational_metrics(d.rename(columns={'p_training_'+a:'p_training'})[['job_id','window_start','window_end','truth','p_training','label_source']],th)
    return dict(acc=(d['prediction_'+a]==d.truth).mean(),macroF1=f1_score(d.truth,d['prediction_'+a],average='macro'),recall=f[t].mean(),win_fpr=f[~t].mean(),auc=roc_auc_score(t,d['p_training_'+a]),job_fpr=op['job_false_positive_rate'],episodes_h=op['false_alert_episodes_per_job_hour'],false_jobs=op['false_alert_jobs'],benign_jobs=op['benign_jobs'])
print(pd.DataFrame({a:summ(m,a) for a in('all','shape')}).round(4).to_string())
fam=[]
for f,d in m.groupby('family'):
    t=d.truth.eq('ml_training')
    r=dict(family=f,n=len(d),jobs=d.job_id.nunique(),train_n=int(t.sum()))
    for a in('all','shape'):
        fl=d['p_training_'+a]>=.5; r['acc_'+a]=(d['prediction_'+a]==d.truth).mean(); r['rec_'+a]=fl[t].mean() if t.any() else np.nan; r['fpr_'+a]=fl[~t].mean() if (~t).any() else np.nan
    fam.append(r)
fam=pd.DataFrame(fam).set_index('family'); fam.to_csv(W+'/family_compare.csv')
A=fam[fam.train_n>=.5*fam.n]; B=fam[fam.train_n<.5*fam.n]
print('\nTRAIN families'); print(A.sort_values('rec_all')[['n','jobs','rec_all','rec_shape','fpr_all','fpr_shape']].round(3).to_string())
print('\nNOT-TRAIN families'); print(B.sort_values('fpr_all',ascending=False)[['n','jobs','fpr_all','fpr_shape']].round(3).to_string())
rng=np.random.default_rng(0)
def ci(x): x=x.dropna().to_numpy(); b=rng.choice(x,(5000,len(x))).mean(1); return round(x.mean(),4),np.quantile(b,[.025,.975]).round(4).tolist(),len(x),f'better {int((x>0).sum())} worse {int((x<0).sum())}'
print('\nfamily-mean change, shape minus all'); print('recall, families with training',ci(fam.rec_shape-fam.rec_all)); print('false alarms, families with non-training',ci(fam.fpr_shape-fam.fpr_all)); print('accuracy',ci(fam.acc_shape-fam.acc_all))
print('\nby hardware'); 
for h,d in m.groupby('hardware'): print(h,{a:{k:round(v,3) for k,v in summ(d,a).items() if k in('acc','recall','win_fpr','auc')} for a in('all','shape')})
print('\nrecall at matched window false-alarm rate (diagnostic only; thresholds read off the test data)')
for q in(.1123,.05,.01): print(q,{a:round(float((m['p_training_'+a][T]>np.quantile(m['p_training_'+a][~T],1-q)).mean()),4) for a in('all','shape')})
