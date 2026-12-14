"""Train-only feature screening with libmine, random-forest TreeSHAP and weekly rank correlations."""
import ctypes as ct
import hashlib
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
import shap

def mine_function():
    folder=Path(tempfile.mkdtemp(prefix="crosskan_mine_"))
    for f,expected in FILE_HASHES.items():
        cache=os.environ.get("CROSSKAN_LIBMINE_DIR")
        content=(Path(cache)/f).read_bytes() if cache else urllib.request.urlopen(f"https://raw.githubusercontent.com/minepy/minepy/1.2.6/libmine/{f}",timeout=30).read()
        if hashlib.sha256(content).hexdigest()!=expected:
            raise ValueError(f"libmine source hash mismatch: {f}")
        (folder/f).write_bytes(content)
    (folder/"wrapper.c").write_text('#include "mine.h"\ndouble mic(int n,double*x,double*y){mine_problem d={n,x,y};mine_parameter p={0.6,15,EST_MIC_APPROX};mine_score*s=mine_compute_score(&d,&p);if(!s)return -1.;double v=mine_mic(s);mine_free_score(&s);return v;}')
    so=folder/"libscreen.so"
    subprocess.run(["cc","-O3","-shared","-fPIC",str(folder/"mine.c"),str(folder/"wrapper.c"),"-lm","-o",str(so)],check=True)
    func=ct.CDLL(str(so)).mic
    arr=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags="C_CONTIGUOUS")
    func.argtypes=[ct.c_int,arr,arr];func.restype=ct.c_double
    return func
FILE_HASHES={'mine.c': '3897bd9d4e70a1e9b6b3c895f629790cd5f14e1a459ae6b6b11077a0c2091d93', 'mine.h': '314930316c10f26a316fcff1e8cddd53aa2e35fe3fab4ed8ed539f0bad1e9401'}

def screen(x,y,mic):
    # x is measured at origin t, y is the observed t+1 target. Keep physical hour grid for TVC.
    valid=np.isfinite(x).all(1)&np.isfinite(y)
    X=np.ascontiguousarray(x[valid]);Y=np.ascontiguousarray(y[valid])
    forest=RandomForestRegressor(n_estimators=100,max_depth=8,min_samples_leaf=5,random_state=42,n_jobs=2)
    forest.fit(X,Y)
    sample=np.linspace(0,len(X)-1,min(512,len(X)),dtype=int)
    importance=np.abs(shap.TreeExplainer(forest).shap_values(X[sample])).mean(0)
    results=[]
    for j in range(x.shape[1]):
        r=[]
        for start in range(0,len(y)-167,24):
            v=x[start:start+168,j];t=y[start:start+168];ok=np.isfinite(v)&np.isfinite(t)
            if ok.sum()<84 or np.ptp(v[ok])==0 or np.ptp(t[ok])==0:continue
            r.append(spearmanr(v[ok],t[ok]).statistic)
        m=mic(len(Y),np.ascontiguousarray(X[:,j]),Y)
        if not 0<=m<=1.000001:raise ValueError("MIC computation failed")
        results.append([m,importance[j],abs(np.mean(r))/(1+np.std(r)) if r else 0,len(r)])
    df=pd.DataFrame(results,columns=["MIC","SHAP","TVC","valid_windows"]);raw=df[["MIC","SHAP","TVC"]]
    scaled=(raw-raw.min())/(raw.max()-raw.min()).replace(0,1);df["score"]=scaled.to_numpy()@[.4,.4,.2]
    return df
