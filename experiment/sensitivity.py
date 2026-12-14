"""Temporal sensitivity at a candidate site. Only observations at or before the forecast origin are inputs."""
import hashlib,time
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import benchmark as bm
from screen import screen,mine_function
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'out'
VARS=['dry_bulb','dew_frost_point','relative_humidity','solar_radiation']
MAP=dict(zip(['air_temperature_2m_C','dew_frost_point_2m_C','relative_humidity_2m_pct','surface_downwelling_shortwave_Wh_m2_per_hour_interval'],VARS))
def frames():
 d=bm.read('ASU')
 w=pd.read_csv(ROOT/'inputs/WEATHER.csv')
 t=pd.to_datetime(w.time_UTC,utc=True).dt.tz_convert('America/Phoenix')
 assert t.dt.tz_localize(None).tolist()==list(d.index) and len(w)==8760
 assert all(t==pd.to_datetime(w.time_America_Phoenix,utc=True).dt.tz_convert('America/Phoenix'))
 weather=w[list(MAP)].rename(columns=MAP).set_axis(d.index)
 assert np.isfinite(weather.to_numpy()).all()
 return d,d.join(weather)
def calculate():
 OUT.mkdir(exist_ok=True)
 D=frames();mic=mine_function();scores=[];bases=[];valrows=[];preds=[];foldrows=[]
 for name,d in zip(['reference','weather'],D):
  for target in bm.TARGETS:
   train=bm.parts(d)[0]; fs=[c for c in d if c!=target]; start=time.time()
   g=screen(train[fs].ffill(limit=3).to_numpy()[:-1],train[target].to_numpy()[1:],mic)
   g['feature']=fs;g['target']=target;g['condition']=name
   for k in ['MIC','SHAP','TVC']:
    den=g[k].max()-g[k].min()
    g[k+'_scaled']=(g[k]-g[k].min())/(den if den else 1.)
   assert np.allclose(g[['MIC_scaled','SHAP_scaled','TVC_scaled']].values@[.4,.4,.2],g.score)
   g=g.sort_values(['score','feature'],ascending=[False,True]);g['rank']=np.arange(1,len(g)+1);g['selected']=g['rank']<=3
   selected=g[g.selected].feature.tolist(); scores.append(g)
   print(name,target,selected,'screen_seconds',round(time.time()-start,1),flush=True)
   model=[]
   for phase,part in zip(['train','validation','test'],bm.parts(d)):
    x,y,orig=bm.windows(part,target,fs);x=x[:,:,[fs.index(f) for f in selected]+[len(fs)]]
    model.append((x,y,orig));foldrows.append(dict(condition=name,target=target,phase=phase,hours=len(part),begin=str(part.index[0]),end=str(part.index[-1]),origins=len(orig),hash=hashlib.sha256(orig.asi8.tobytes()).hexdigest()))
   (a,y,_),(b,v,_),(c,t,orig)=model
   flat=lambda x:x.reshape(len(x),-1)
   sc=StandardScaler().fit(flat(a));A,B,C=[sc.transform(flat(q)) for q in [a,b,c]]
   trials=[]
   for alpha in np.logspace(-3,3,7):
    m=Ridge(alpha=float(alpha)).fit(A,y);vm=float(np.square(m.predict(B)-v).mean());trials.append((vm,alpha,m));valrows.append(dict(condition=name,target=target,alpha=alpha,validation_mse=vm))
   _,alpha,reg=min(trials,key=lambda q:q[0])
   for arm,yp in [('Seasonal-24',c[:,:4,-1]),('Ridge-ARX',reg.predict(C))]:
    pr=bm.frame_predictions('ASU',target,arm,orig,t,yp);pr['condition']=name;preds.append(pr)
    bases.append(dict(condition=name,target=target,model=arm,selected=','.join(selected),alpha=alpha if arm=='Ridge-ARX' else None,**bm.metrics(t,yp)))
 pd.concat(scores).to_csv(OUT/'screen.csv',index=False)
 pd.DataFrame(bases).to_csv(OUT/'baselines.csv',index=False);pd.DataFrame(valrows).to_csv(OUT/'ridge_grid.csv',index=False);pd.DataFrame(foldrows).to_csv(OUT/'folds.csv',index=False)
 pd.concat(preds).to_csv(OUT/'baseline_predictions.csv.gz',index=False)
if __name__=='__main__': calculate()
