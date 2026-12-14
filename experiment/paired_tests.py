"""Paired seed/origin block intervals and lead-specific HAC tests with Holm adjustment."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student
OUT=Path(__file__).resolve().parent/'output'
CONTRASTS=[
 ('TCA within CrossLinear', 'neural','M2','neural','M1'),
 ('TCA within CrossKAN', 'neural','M5','neural','M3'),
 ('Spline addition','neural','M5','neural','M2'),
 ('Spline versus MLP','neural','M5','neural','M4'),
 ('Validation ALA versus fixed','optimizer_models','ALA','neural','M5'),
 ('ALA versus grid','optimizer_models','ALA','grid_models','M5'),
 ('Tuned spline versus tuned CrossLinear','grid_models','M5','grid_models','M2'),
 ('Tuned spline versus tuned MLP','grid_models','M5','grid_models','M4'),
 ('Validation ALA versus ridge','optimizer_models','ALA','statistical','Ridge-ARX')]
DEEP_CONTROLS=['DLinear','iTransformer','PatchTST','Transformer','Informer','Nonstationary_Transformer','FEDformer','TimesNet']
CONTRASTS += [('ALA versus '+arm,'optimizer_models','ALA','grid_models',arm) for arm in DEEP_CONTROLS]
CONTRASTS += [('Winter versus summer '+arm,'winter_models','winter_'+arm,'winter_models','summer_'+arm) for arm in ['M2','M4','M5']]

def block_interval(d,block,draws=2000):
    """Resample seed labels and common time blocks. A block begins at any origin, with circular wrap."""
    m,n=d.shape
    whole,tail=divmod(n,block)
    doubled=np.concatenate([d,d],axis=1)
    accum=np.pad(doubled.cumsum(axis=1),((0,0),(1,0)))
    idx=np.arange(n)
    sums=accum[:,idx+block]-accum[:,idx]
    rest=accum[:,idx+tail]-accum[:,idx]
    rng=np.random.default_rng(1412)
    vals=[]
    for ignored in range(draws//100):
        times=rng.integers(n,size=(100,whole))
        seeds=rng.integers(m,size=(100,m)) if m>1 else np.zeros((100,1),int)
        batch=sums[:,times].sum(axis=-1).T
        if tail:batch+=rest[:,rng.integers(n,size=100)].T
        vals.extend(np.take_along_axis(batch,seeds,axis=1).mean(axis=1)/n)
    return np.quantile(vals,[.025,.975])
def dm(loss,horizon,lag):
    n=len(loss);z=loss-loss.mean()
    variance=(z@z)/n
    for k in range(1,min(lag,n-1)+1):
        variance+=2*(1-k/(lag+1))*(z[:-k]@z[k:])/n
    if variance<=0:return None,None
    h=horizon
    statistic=(loss.mean()/np.sqrt(variance/n))*np.sqrt((n+1-2*h+h*(h-1)/n)/n)
    return statistic,2*student.sf(abs(statistic),df=n-1)
def adjust(df):
    df['p_holm']=np.nan
    df['holm_family']=df.contrast.map(lambda n: 'ALA versus eight archived controls' if n in {'ALA versus '+arm for arm in DEEP_CONTROLS} else n)
    for _,g in df.dropna(subset=['p']).groupby(['holm_family','bandwidth']):
        s=g['p'].sort_values()
        adjusted=np.maximum.accumulate(np.minimum(1,s.to_numpy()*(len(s)-np.arange(len(s)))))
        df.loc[s.index,'p_holm']=adjusted
    return df
def main():
    runs=pd.read_csv(OUT/'verified_runs.csv')
    raw=pd.read_csv(OUT/'baseline_predictions.csv.gz')
    intervals=[];tests=[]
    for (ds,target),g in runs.groupby(['dataset','target']):
        @lru_cache(maxsize=24)
        def get(fam,arm):
            if fam=='statistical':
                sub=raw[(raw.dataset==ds)&(raw.target==target)&(raw.model==arm)]
                return {None:(sub.forecast-sub.actual).abs().to_numpy().reshape(-1,4)}
            sub=g[(g.family==fam)&(g.variant==arm)]
            d={}
            for r in sub.itertuples():
                p=pd.read_csv(OUT/r.prediction_file,usecols=['actual','forecast'])
                d[r.seed]=(p.forecast-p.actual).abs().to_numpy().reshape(-1,4)
            return d
        for name,af,a,bf,b in CONTRASTS:
            x,y=get(af,a),get(bf,b)
            matched=sorted(x if bf=='statistical' else x.keys()&y.keys())
            if not matched:continue
            d=np.stack([x[i]-y[None if bf=='statistical' else i] for i in matched])
            ds_time=d.mean(2)
            row=dict(dataset=ds,target=target,contrast=name,first=a,reference=b,seeds=len(matched),
                    origins=d.shape[1],delta_MAE=d.mean(),sd_seed=ds_time.mean(1).std(ddof=1) if len(matched)>1 else None)
            for block in [24,168]:
                row[f'lo_{block}'],row[f'hi_{block}']=block_interval(ds_time,block)
            intervals.append(row)
            for h in range(1,5):
                loss=d[:,:,h-1].mean(0)
                for lag in [24,168]:
                    stat,p=dm(loss,h,lag)
                    tests.append(dict(dataset=ds,target=target,contrast=name,seeds=len(matched),lead=h,
                                      bandwidth=lag,delta_MAE=loss.mean(),DM_HLN=stat,p=p))
    if intervals:pd.DataFrame(intervals).to_csv(OUT/'paired_neural.csv',index=False)
    if tests:adjust(pd.DataFrame(tests)).to_csv(OUT/'paired_DM.csv',index=False)
if __name__=='__main__':main()
