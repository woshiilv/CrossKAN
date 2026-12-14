"""Matched hardware, seed and configuration. Only change the admissible input series."""
import hashlib,json,zipfile,time
from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd,torch
import neural, sensitivity as sx
P=Path(__file__).resolve().parent; O=P/'gpu'
SEEDS=neural.SEEDS
def atom(path,body):
 tmp=path.with_suffix(path.suffix+'.part');tmp.write_text(json.dumps(body,ensure_ascii=False,allow_nan=False));tmp.replace(path)
def main():
 if not torch.cuda.is_available():raise RuntimeError('Paired training requires CUDA')
 O.mkdir(exist_ok=True)
 gpu=torch.cuda.get_device_name(0)
 if (O/'plan.json').exists() and json.loads((O/'plan.json').read_text())['card']!=gpu:
  raise RuntimeError('Use the same GPU model for all pairs or start in a fresh checkout.')
 torch.set_num_threads(2)
 S=pd.read_csv(P/'out/screen.csv'); D=dict(zip(['reference','weather'],sx.frames()))
 parameters=json.loads((P/'parameters.json').read_text())
 def fs(c,t,full=False):
  g=S[(S.condition==c)&(S.target==t)].sort_values('rank')
  return tuple((g if full else g[g.selected]).feature)
 @lru_cache(maxsize=20)
 def arr(c,t,features):
  neural.read=lambda _:D[c]
  return neural.split_arrays('ASU',t,list(features),True)
 labels=['neural-M1','neural-M3','neural-M2','neural-M4','neural-M5','optimizer_models-ALA','grid_models-M2','grid_models-M4','grid_models-M5']+['grid_models-'+s for s in ['DLinear','iTransformer','PatchTST','Transformer','Informer','Nonstationary_Transformer','TimesNet','FEDformer']]
 groups=[]
 for label in labels:
  for target in neural.TARGETS:
   isfull=label in ['neural-M1','neural-M3']
   if fs('reference',target,isfull)!=fs('weather',target,isfull):
    groups.append((target,label,isfull))
 print('GROUPS',[(t,l) for t,l,f in groups], 'total fits',len(groups)*20,flush=True)
 atom(O/'plan.json',dict(groups=[(t,l) for t,l,f in groups],seeds=SEEDS,card=gpu,expected_fits=len(groups)*20))
 device=torch.device('cuda')
 for target,label,isfull in groups:
  # Two checkpoints per comparison, each with five paired seeds.
  for chunk,seeds in enumerate([SEEDS[:5],SEEDS[5:]]):
   gid=f'{target}__{label}__{chunk}';z=O/(gid+'.zip')
   if z.exists():continue
   g=O/gid;g.mkdir(exist_ok=True)
   for seed in seeds:
    cfg=parameters[f'{target}/{label}/{seed}']; arm=cfg['arm']
    for cond in ['reference','weather']:
     pre=g/f'{cond}_{seed}';meta=pre.with_suffix('.json');pred=pre.with_suffix('.npz')
     if meta.is_file() and pred.is_file():continue
     features=fs(cond,target,isfull);arrays,mu,sd=arr(cond,target,features)
     net,m=neural.fit(P/'source',arm,arrays,seed,cfg['lr'],cfg['d'],cfg['w'],50,device)
     x,_,orig,y=arrays[2]
     with torch.inference_mode():
      pr=torch.cat([net.forecast(q.to(device))[:,:,0].cpu() for q in x.split(256)]).numpy()*sd+mu
     assert len(orig)>0 and np.isfinite(pr).all()
     np.savez_compressed(pred,actual=y,forecast=pr,origin=orig.to_numpy(dtype='datetime64[ns]').astype('int64'))
     m.update(condition=cond,target=target,model=label,code_arm=arm,features=list(features),gpu=gpu,torch=str(torch.__version__),n_origins=len(orig),prediction_sha256=hashlib.sha256(pred.read_bytes()).hexdigest(),R2=float(1-np.square(pr-y).sum()/np.square(y-y.mean()).sum()),**sx.bm.metrics(y,pr))
     atom(meta,m);del net
     atom(O/'progress.json',dict(group=gid,seed=seed,condition=cond,device=gpu,completed_archives=len(list(O.glob('*.zip'))),time=time.time()))
   tmp=z.with_suffix('.partial')
   with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as zz:
    for f in sorted(g.iterdir()):zz.write(f,gid+'/'+f.name)
   tmp.replace(z);print('FINISHED',gid,flush=True)
   atom(O/'index.json',{v.name:hashlib.sha256(v.read_bytes()).hexdigest() for v in sorted(O.glob('*.zip'))})
 atom(O/'done.json',dict(archives=len(list(O.glob('*.zip'))),expected=2*len(groups),gpu=gpu))
if __name__=='__main__':main()
