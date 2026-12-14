"""Data-free release test. Does not train the scientific experiments."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np, torch, pandas as pd
from benchmark import windows, metrics
from neural import model_factory
from deep import NAMES
import optimizers
torch.set_num_threads(1)
rng=np.random.default_rng(42)
d=pd.DataFrame(rng.normal(size=(96,2)), columns=['weather','electricity'],index=pd.date_range('2023-01-01',periods=96,freq='h'))
x,y,o=windows(d,'electricity',['weather'])
assert x.shape==(69,24,2) and y.shape==(69,4) and (metrics(y,y)['MAE']==0)
x=torch.tensor(x[:2],dtype=torch.float32)
for arm in ['M1','M2','M3','M4','M5','M6',*NAMES]:
    torch.manual_seed(42);net=model_factory(Path(__file__).resolve().parent/'source',arm,2,32,48).eval()
    with torch.no_grad(): pred=net.forecast(x)
    assert pred.shape==(2,4,1) and torch.isfinite(pred).all(),arm
    print('PASS',arm,flush=True)
for m in optimizers.NAMES:
    r=optimizers.run(m,lambda v:np.square(v).sum(),42)
    assert r['n_evaluations']==300,m
    print('PASS',m,r['n_evaluations'],flush=True)
