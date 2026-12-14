"""Audit the consequence of multiplying the decoded forecast by the target-window SD."""
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark import ROOT,read,parts,windows
out=ROOT/'output'
r=read('BDG2');p=parts(r)[2];t='hotwater'
features=[c for c in r if c!=t];x,y,o=windows(p,t,features)
flat=(x[:,:,-1]==0).all(1)
zero_future=(y==0).all(1)
rows=[]
for label,sel in [('all_zero_history',flat),('all_zero_history_some_future_demand',flat&~zero_future),('nonzero_history',~flat)]:
 rows.append(dict(group=label,origins=int(sel.sum()),nonzero_labels=int((y[sel]!=0).sum()),
                  mean_absolute_error_if_always_zero=float(np.abs(y[sel]).mean()) if sel.any() else None))
pd.DataFrame(rows).to_csv(out/'fox_heating_flat_history.csv',index=False)
print(rows)
