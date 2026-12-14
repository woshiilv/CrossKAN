"""Paired circular moving-block bootstrap of per-origin, lead-averaged absolute error."""
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent/"output"
pred=pd.read_csv(root/"baseline_predictions.csv.gz",parse_dates=["origin"])
pred["loss"]=abs(pred.forecast-pred.actual)
rows=[]
for (ds,t),g in pred.groupby(["dataset","target"]):
    wide=g.groupby(["origin","model"]).loss.mean().unstack()
    assert wide.notna().all().all() and wide.index.to_series().diff().dropna().eq(pd.Timedelta(hours=1)).all()
    diff=(wide["Ridge-ARX"]-wide["Seasonal-24"]).to_numpy();n=len(diff)
    for b in [24,168]:
        rng=np.random.default_rng(1412);means=[]
        for _ in range(2000):
            idx=(rng.integers(0,n,size=(n+b-1)//b)[:,None]+np.arange(b))%n
            means.append(diff[idx.ravel()[:n]].mean())
        lo,hi=np.quantile(means,[.025,.975])
        rows.append(dict(dataset=ds,target=t,block_hours=b,n_origins=n,delta_mae=diff.mean(),lo=lo,hi=hi))
pd.DataFrame(rows).to_csv(root/"paired_baselines.csv",index=False)
