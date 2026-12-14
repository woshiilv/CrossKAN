"""Post hoc season sensitivity. Summer/winter comparisons keep training samples and test origins fixed."""
from pathlib import Path
import argparse, json, sys, time
import numpy as np
import pandas as pd
from benchmark import ROOT,read,parts,windows,frame_predictions,metrics
OUT=ROOT/'output'
T='hotwater'
def part_data():
    d=read('BDG2')
    return d,d.loc[:'2016-11-30'],d.loc['2016-12-01':'2017-02-28'],parts(d)[1],parts(d)[2]
def screen_early():
    from screen import screen,mine_function
    d,train,*_=part_data()
    cols=[c for c in d if c!=T]
    scores=screen(train[cols].ffill(limit=3).to_numpy()[:-1],train[T].to_numpy()[1:],mine_function())
    scores['feature']=cols
    scores.sort_values(['score','feature'],ascending=[False,True],inplace=True)
    scores['selected']=np.arange(len(scores))<3
    scores.to_csv(OUT/'winter_screen.csv',index=False)
def run():
    import neural,torch
    torch.set_num_threads(2)
    device=torch.device('cuda'); d,train,winter,summer,test=part_data()
    scores=pd.read_csv(OUT/'winter_screen.csv')
    fs=scores[scores.selected].feature.tolist()
    cols=[c for c in d if c!=T]
    ix=[cols.index(c) for c in fs]+[len(cols)]
    mats=[]
    for part in (train,winter,summer,test):
        x,y,origins=windows(part,T,cols);mats.append((x[:,:,ix],y,origins))
    x=mats[0][0];mu=x.mean((0,1));sd=x.std((0,1)).clip(1e-8)
    scaled=[(torch.tensor((x-mu)/sd,dtype=torch.float32),torch.tensor((y-mu[-1])/sd[-1],dtype=torch.float32),o,y) for x,y,o in mats]
    for seed in neural.SEEDS:
        for arm in ['M2','M4','M5']:
            for j,season in [(1,'winter'),(2,'summer')]:
                out=OUT/'winter_models'/season/f'BDG2_hotwater_{arm}_s{seed}_e50'
                if (out/'metrics.json').exists():continue
                out.mkdir(parents=True,exist_ok=True)
                net,rec=neural.fit(ROOT/'source',arm,[scaled[0],scaled[j]],seed,.0001,64,100,50,device)
                x,_,origins,y=scaled[3]
                with torch.inference_mode():
                    pred=torch.cat([net.forecast(q.to(device))[:,:,0].cpu() for q in x.split(256)]).numpy()*sd[-1]+mu[-1]
                frame_predictions('BDG2',T,arm,origins,y,pred).to_csv(out/'prediction.csv.gz',index=False)
                rec.update(dataset='BDG2',target=T,arm=arm,features=fs,season=season,device=torch.cuda.get_device_name(),
                           train_end=str(train.index[-1]),validation_start=str((winter if j==1 else summer).index[0]),
                           validation_end=str((winter if j==1 else summer).index[-1]),
                           validation_mse=rec['val_mse_standardized']*sd[-1]**2,**metrics(y,pred))
                temp=out/'metrics.tmp';temp.write_text(json.dumps(rec,indent=2));temp.replace(out/'metrics.json')
                print(season,arm,seed,rec['MAE'],rec['best_epoch'],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--screen',action='store_true');a=ap.parse_args()
    if a.screen:screen_early()
    else:run()
