"""Numerically equivalent, faster versions of extract_enhanced_features and cross_rank_features (checked by check_fast.py)."""
import re, numpy as np, pandas as pd
import classifier.threeway_improved as T
import classifier.multinode_features as M
from classifier.threeway_improved import RAW_SIGNALS, _extract_enhanced_features_complete, fft_dominant_period, fft_peak_power
DEPS={"gpu_utilization_pct":("gpu_util","duty_cycle","idle_frac","util_transitions","util_burstiness","util_per_sm","power_per_util","mem_util_per_gpu","mem_util_minus_gpu","mem_util_at_high","mem_util_burst"),
"power_draw_w":("power",),"mem_used_mb":("mem_used","mem_slope","mem_second_half"),"mem_utilization_pct":("mem_util","power_per_mem_util"),
"sm_clock_mhz":("sm_clock","util_per_sm"),"pcie_tx_mbps":("pcie",),"pcie_rx_mbps":("pcie",)}
_cache={}
def _dependents(sig,keys):
    k=(sig,keys)
    if k not in _cache:
        needles=DEPS.get(sig,(sig,)); out=[]
        for key in keys:
            d=key.startswith(sig) or any(n in key for n in needles)
            if sig=="power_draw_w": d=key.startswith((sig,"power_")) or bool(re.fullmatch(r"acf\d+_power",key))
            if d: out.append(key)
        _cache[k]=out
    return _cache[k]
def extract(chunk):
    n=len(chunk); missing=[]; cols={}
    for sig in dict.fromkeys(RAW_SIGNALS+[c for c in chunk if c.startswith(("dcgm_","encoder_","decoder_"))]):
        if sig in chunk:
            v=chunk[sig].to_numpy()
            if v.dtype.kind not in "fiu": v=pd.to_numeric(chunk[sig],errors="coerce").to_numpy(dtype=float,na_value=np.nan)
            if v.dtype.kind!="f": v=v.astype(float)
        else: v=np.full(n,np.nan)
        with np.errstate(invalid="ignore"): ok=np.isfinite(v)&(v>=0)
        k=int(ok.sum())
        if k/n<0.8: missing.append(sig)
        if k==0: v=np.zeros(n,v.dtype)
        elif k<n: i=np.arange(n); v=np.interp(i,i[ok],v[ok].astype(float)).astype(v.dtype)
        cols[sig]=v
    feats=_extract_enhanced_features_complete(pd.DataFrame(cols))
    keys=tuple(feats)
    for sig in missing:
        for key in _dependents(sig,keys): feats[key]=np.nan
    return feats
def lags(A,max_lag=5):
    """abs(_best_lag) for every column pair i<j; near-ties use the original scalar code."""
    n,r=A.shape; iu=np.triu_indices(r,1); sd=A.std(0); flat=sd<1e-9
    Z=(A-A.mean(0))/(sd+1e-12); order=sorted(range(-min(max_lag,n-1),min(max_lag,n-1)+1),key=abs)
    C=[]
    for l in order:
        if l<0: c=Z[-l:].T@Z[:n+l]/(n+l)
        elif l>0: c=Z[:n-l].T@Z[l:]/(n-l)
        else: c=Z.T@Z/n
        C.append(c[iu])
    C=np.array(C); best=C.argmax(0); top=np.sort(C,axis=0)
    out=np.abs(np.array(order))[best].astype(float)
    for p in np.flatnonzero(top[-1]-top[-2]<1e-9) if len(order)>1 else []:
        out[p]=abs(M._best_lag(A[:,iu[0][p]],A[:,iu[1][p]]))
    out[flat[iu[0]]|flat[iu[1]]]=0.0
    return out
def cross_rank(job_win):
    feats={}; ranks=sorted(job_win["rank"].dropna().unique()); feats["xr_n_ranks"]=float(len(ranks))
    if "gpu_utilization_pct" in job_win.columns and ranks:
        feats["xr_active_ranks_frac"]=float((job_win.groupby("rank")["gpu_utilization_pct"].max()>10).mean())
    for sig in M.XR_SIGNALS:
        mat,node=M._stream_matrix(job_win,sig)
        if mat is None: continue
        A=mat.to_numpy(dtype=mat.dtypes.iloc[0]); r=A.shape[1]; iu=np.triu_indices(r,1); sd=A.std(0); flat=sd<1e-9
        with np.errstate(all="ignore"): R=np.corrcoef(A,rowvar=False,dtype=np.float64)[iu]
        R=np.where(np.isfinite(R)&~flat[iu[0]]&~flat[iu[1]],R,0.0)
        feats[f"xr_corr_mean_{sig}"]=float(R.mean()); feats[f"xr_corr_min_{sig}"]=float(R.min()); feats[f"xr_corr_frachi_{sig}"]=float((R>0.5).mean())
        nd=np.array([str(node.get(c)) for c in mat.columns]); same=nd[iu[0]]==nd[iu[1]]
        if (~same).any() and same.any():
            im,am=float(R[~same].mean()),float(R[same].mean())
            feats[f"xr_corr_internode_mean_{sig}"]=im; feats[f"xr_corr_intranode_mean_{sig}"]=am; feats[f"xr_corr_inter_minus_intra_{sig}"]=im-am
        L=lags(A)
        feats[f"xr_lag_median_{sig}"]=float(np.median(L)); feats[f"xr_lag_iqr_{sig}"]=float(np.subtract(*np.percentile(L,[75,25])))
        feats[f"xr_fft_period_disp_{sig}"]=float(np.std([fft_dominant_period(A[:,c]) for c in range(r)]))
        feats[f"xr_fft_peakpow_min_{sig}"]=float(np.min([fft_peak_power(A[:,c]) for c in range(r)]))
        lo=mat<mat.quantile(0.25); shared=(lo.sum(axis=1)>=0.75*r); den=lo.any(axis=1).sum()
        feats[f"xr_dip_coalign_{sig}"]=float(shared.sum()/den) if den else 0.0
        means=mat.mean(axis=0).values; feats[f"xr_level_spread_{sig}"]=float(means.std()/(abs(means.mean())+1e-9))
    return feats
def patch(): M.extract_enhanced_features=extract; M.cross_rank_features=cross_rank
