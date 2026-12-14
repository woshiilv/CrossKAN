"""Corrected chronological baselines. All errors use native target units."""
from pathlib import Path
import json,time,sys,platform
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


ROOT=Path(__file__).resolve().parent
OUT=ROOT/"output"
TARGETS=["electricity","hotwater","chilledwater"]
def read(dataset, input_dir=None):
    input_dir = ROOT / "inputs" if input_dir is None else Path(input_dir)
    d=pd.read_csv(input_dir / f"{dataset}.csv",parse_dates=["timestamp"]).set_index("timestamp")
    assert d.index.is_unique and d.index.to_series().diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
    for n,v,period in [("hour",d.index.hour,24),("weekday",d.index.dayofweek,7)]:
        d[n+"_sin"]=np.sin(2*np.pi*v/period);d[n+"_cos"]=np.cos(2*np.pi*v/period)
    return d
def parts(d):
    n=len(d);return [d.iloc[:7*n//10],d.iloc[7*n//10:8*n//10],d.iloc[8*n//10:]]
def windows(part,target,features):
    # No input/label window straddles a partition. Labels are always observed meter readings.
    n=len(part);start=np.arange(n-27)
    inp=part[[*features,target]].ffill(limit=3).to_numpy()[start[:,None]+np.arange(24)]
    y=part[target].to_numpy()[start[:,None]+24+np.arange(4)]
    keep=np.isfinite(inp).all((1,2))&np.isfinite(y).all(1)
    return inp[keep],y[keep],part.index[start[keep]+23]
def metrics(y,p):
    e=p-y;z=y!=0
    return {"MAE":float(np.abs(e).mean()),"RMSE":float(np.sqrt(np.square(e).mean())),"MAPE_nonzero":float(np.mean(np.abs(e[z]/y[z]))*100) if z.any() else None,"nonzero_n":int(z.sum())}
def frame_predictions(dataset,targ,name,origins,y,p):
    return pd.DataFrame(dict(dataset=dataset,target=targ,model=name,origin=np.repeat(origins,4),lead=np.tile(np.arange(1,5),len(y)),actual=y.ravel(),forecast=p.ravel()))
def main():
    from screen import screen,mine_function
    OUT.mkdir(exist_ok=True);mic=mine_function();scores=[];rows=[];forecasts=[];folds=[];val=[]
    for dataset in ["ASU","BDG2"]:
        d=read(dataset);parts3=parts(d)
        for target in TARGETS:
            all_feat=[s for s in d.columns if s!=target];train=parts3[0]
            s=screen(train[all_feat].ffill(limit=3).to_numpy()[:-1],train[target].to_numpy()[1:],mic)
            s["feature"]=all_feat;s["dataset"]=dataset;s["target"]=target;s=s.sort_values(["score","feature"],ascending=[False,True])
            s["selected"]=np.arange(len(s))<3;scores.append(s)
            fs=s.feature.iloc[:3].tolist()
            modeldata=[]
            for part,phase in zip(parts3,["train","validation","test"]):
                # Shared complete-case mask defined over every admissible input, used by all arms.
                full,y,o=windows(part,target,all_feat); x=full[:,:,[all_feat.index(f) for f in fs]+[len(all_feat)]]
                modeldata.append((x,y,o))
                folds.append(dict(dataset=dataset,target=target,phase=phase,begin=str(part.index[0]),end=str(part.index[-1]),hours=len(part),windows=len(y),zero_labels=int((y==0).sum())))
            (a,y,_),(b,v,_),(c,t,origins)=modeldata
            flat=lambda x:x.reshape(len(x),-1)
            sc=StandardScaler().fit(flat(a));A,B,C=[sc.transform(flat(x)) for x in (a,b,c)]
            trials=[];start=time.perf_counter()
            for alpha in np.logspace(-3,3,7):
                reg=Ridge(alpha=float(alpha)).fit(A,y);mse=float(np.square(reg.predict(B)-v).mean())
                trials.append((mse,alpha,reg));val.append(dict(dataset=dataset,target=target,alpha=alpha,val_mse=mse))
            _,alpha,reg=min(trials,key=lambda r:r[0]);elapsed=time.perf_counter()-start
            for name,p in [("Seasonal-24",c[:,:4,-1]),("Ridge-ARX",reg.predict(C))]:
                rows.append(dict(dataset=dataset,target=target,model=name,n_origins=len(t),**metrics(t,p),alpha=alpha if name=="Ridge-ARX" else None,search_fit_s=elapsed if name=="Ridge-ARX" else 0))
                forecasts.append(frame_predictions(dataset,target,name,origins,t,p))
            print(dataset,target,fs,len(t),flush=True)
    pd.concat(scores).to_csv(OUT/"screen.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"baselines.csv",index=False)
    pd.DataFrame(folds).to_csv(OUT/"folds.csv",index=False)
    pd.DataFrame(val).to_csv(OUT/"ridge_validation.csv",index=False)
    pd.concat(forecasts).to_csv(OUT/"baseline_predictions.csv.gz",index=False)
    (OUT/"baseline_environment.json").write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__),indent=2))
if __name__=="__main__":main()
