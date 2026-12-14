"""Generate training-only Fox rankings in a fresh checkout without the campus extract."""
from pathlib import Path
import numpy as np
import pandas as pd
from screen import screen, mine_function
from benchmark import read, parts, TARGETS, OUT
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    dest=OUT/'screen.csv'
    if dest.exists():
        raise SystemExit('screen.csv already exists. Use a fresh extraction for the Fox-only workflow.')
    train=parts(read('BDG2'))[0]
    mic=mine_function()
    scores=[]
    for target in TARGETS:
        features=[c for c in train.columns if c!=target]
        g=screen(train[features].ffill(limit=3).to_numpy()[:-1], train[target].to_numpy()[1:],mic)
        g['feature']=features; g['target']=target; g['dataset']='BDG2'
        g=g.sort_values(['score','feature'],ascending=[False,True]);g['selected']=np.arange(len(g))<3
        scores.append(g)
    pd.concat(scores,ignore_index=True).to_csv(dest,index=False)
