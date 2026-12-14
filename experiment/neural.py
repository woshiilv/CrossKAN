"""Controlled ASU / Fox reruns, using the archived CrossLinear encoder and forecast head.

M1/M2: archived CrossLinear. M3/M5: archived CrossKAN (one spline layer before
the shared decoder). M4: a parameter-matched SiLU MLP at the same location.
M6: M5 with validation-selected ALA parameters. --search never reads test targets.
"""
import argparse, copy, importlib.util, json, math, os, platform, random, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
from benchmark import ROOT, TARGETS, read, parts, windows, metrics, frame_predictions

SEEDS=[42,101,203,307,409,503,607,709,811,907]
def model_path(src):
    p=Path(src)
    if (p/"models"/"CrossLinear_kan.py").exists():return p
    return next(p.rglob("COSS+KAN/CrossLinear-KAN"))
def model_factory(src,arm,n,dim,width):
    if not arm.startswith("M"):
        from deep import factory
        return factory(Path(src).parent/"comparators",arm,n,dim,width)
    base=model_path(src);sys.path.insert(0,str(base.resolve()))
    from models.CrossLinear import Model as Linear
    from models.CrossLinear_kan import Model as Spline
    cfg=SimpleNamespace(task_name="short_term_forecast",features="MS",dec_in=n,seq_len=24,pred_len=4,patch_len=16,alpha=1.,beta=1.,d_model=dim,d_ff=width)
    if arm in ("M1","M2"):return Linear(cfg)
    net=Spline(cfg)
    if arm=="M4":
        size=sum(p.numel() for p in net.kan_layer.parameters())
        h=max(1,round((size-dim)/(2*dim+1)))
        net.kan_layer=nn.Sequential(nn.Linear(dim,h),nn.SiLU(),nn.Linear(h,dim))
    return net
def split_arrays(ds,target,selected,include_test):
    d=read(ds);features=[c for c in d if c!=target]
    ix=[features.index(f) for f in selected]+[len(features)]
    arrays=[]
    for part in parts(d)[:3 if include_test else 2]:
        x,y,o=windows(part,target,features);arrays.append((x[:,:,ix],y,o))
    x0,y0,_=arrays[0]
    # Per-channel scaling uses train inputs only. Target scale is shared between input and output.
    mu=x0.mean((0,1));sd=x0.std((0,1)).clip(1e-8)
    pairs=[(torch.tensor((x-mu)/sd,dtype=torch.float32),torch.tensor((y-mu[-1])/sd[-1],dtype=torch.float32),o,y) for x,y,o in arrays]
    return pairs,float(mu[-1]),float(sd[-1])
def fit(src,arm,arrays,seed,lr,dim,width,epochs,device):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=="cuda":torch.cuda.manual_seed_all(seed);torch.cuda.reset_peak_memory_stats(device)
    net=model_factory(src,arm,arrays[0][0].shape[-1],dim,width).to(device)
    params=sum(p.numel() for p in net.parameters() if p.requires_grad)
    opt=torch.optim.Adam(net.parameters(),lr=lr);gen=torch.Generator().manual_seed(seed)
    x,y=arrays[0][:2];vx,vy=arrays[1][:2];hist=[];best=float("inf");best_epoch=0
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        net.train()
        for ix in torch.randperm(len(x),generator=gen).split(256):
            out=net.forecast(x[ix].to(device))[:,:,0]
            loss=nn.functional.mse_loss(out,y[ix].to(device));opt.zero_grad();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():
            v=torch.cat([net.forecast(q.to(device))[:,:,0].cpu() for q in vx.split(256)])
            mse=float((v-vy).square().mean())
        if not np.isfinite(mse): raise RuntimeError("nonfinite validation loss")
        hist.append(mse)
        if mse<best:
            best=mse;best_epoch=epoch;state=copy.deepcopy({k:v.detach().cpu() for k,v in net.state_dict().items()})
        elif epoch-best_epoch>=10:break
    net.load_state_dict(state);net.eval()
    timing=time.perf_counter()-start
    peak=torch.cuda.max_memory_allocated(device)/2**20 if device.type=="cuda" else None
    return net,dict(seed=seed,learning_rate=lr,dimension=dim,width=width,epochs=len(hist),best_epoch=best_epoch,val_mse_standardized=best,validation_curve=hist,params=params,training_seconds=timing,peak_allocated_MiB=peak)
def main():
    from deep import NAMES
    ap=argparse.ArgumentParser();ap.add_argument("--source",required=True);ap.add_argument("--dataset",choices=["ASU","BDG2"],default="ASU");ap.add_argument("--target",choices=TARGETS,default="electricity")
    ap.add_argument("--arm",choices=["M1","M2","M3","M4","M5","M6"]+NAMES,default="M5");ap.add_argument("--seed",type=int,default=42);ap.add_argument("--epochs",type=int,default=50)
    ap.add_argument("--device",default="cuda");ap.add_argument("--search",action="store_true");ap.add_argument("--optimizer",choices=["ALA","random"],default="ALA");ap.add_argument("--budget",type=int,default=300);ap.add_argument("--config",type=Path);ap.add_argument("--out",type=Path,default=ROOT/"output"/"neural");a=ap.parse_args()
    device=torch.device(a.device);torch.set_num_threads(2)
    if device.type=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA runtime unavailable")
    if a.arm=="M6" and not a.search and a.config is None:ap.error("M6 needs validation-selected --config")
    score=pd.read_csv(ROOT/"output"/"screen.csv");g=score[(score.dataset==a.dataset)&(score.target==a.target)]
    fs=g.sort_values("score",ascending=False).feature.tolist() if a.arm in ("M1","M3") else g[g.selected].feature.tolist()
    vals,mu,sd=split_arrays(a.dataset,a.target,fs,not a.search)
    label=f"{a.dataset}_{a.target}_{a.arm}_s{a.seed}_e{a.epochs}"
    if a.search:label+=f"_{a.optimizer}_b{a.budget}"
    a.out.mkdir(exist_ok=True,parents=True);out=a.out/label;out.mkdir(exist_ok=True)
    device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor() or str(device)
    from search import optimize
    if a.search:
        if a.arm!="M6":ap.error("use --arm M6 for search")
        log=out/"trials.jsonl"
        if log.exists():raise FileExistsError("Use a fresh --out directory for a new search")
        def objective(v):
            lr,dim,w=float(v[0]),int(np.rint(v[1])),int(np.rint(v[2]))
            _,info=fit(a.source,"M5",vals,a.seed,lr,dim,w,a.epochs,device)
            info.update(validation_mse=info["val_mse_standardized"]*sd**2)
            with log.open("a") as f:f.write(json.dumps(info)+"\n")
            return info["validation_mse"]
        cfg=optimize(objective,a.seed,a.budget,a.optimizer)
        cfg.update(dataset=a.dataset,target=a.target,search_seed=a.seed,source="validation",optimizer=a.optimizer,n_evaluations=a.budget)
        (out/"best.json").write_text(json.dumps(cfg,indent=2));return
    cfg=json.loads(a.config.read_text()) if a.config else dict(learning_rate=.0001,dimension=64,width=100)
    if a.config and (cfg["dataset"],cfg["target"],cfg["source"])!=(a.dataset,a.target,"validation"):raise ValueError("Search configuration belongs to another task")
    net,meta=fit(a.source,a.arm,vals,a.seed,cfg["learning_rate"],cfg["dimension"],cfg["width"],a.epochs,device)
    x,_,origins,y=vals[2]
    with torch.inference_mode():
        pred=torch.cat([net.forecast(q.to(device))[:,:,0].cpu() for q in x.split(256)]).numpy()*sd+mu
        sample=x[:1].to(device)
        for _ in range(20):net.forecast(sample)
        if device.type=="cuda":torch.cuda.synchronize()
        tick=time.perf_counter()
        for _ in range(100):net.forecast(sample)
        if device.type=="cuda":torch.cuda.synchronize()
    meta.update(R2=float(1-np.square(pred-y).sum()/np.square(y-y.mean()).sum()) if np.var(y)>0 else None, dataset=a.dataset,target=a.target,arm=a.arm,features=fs,validation_mse=meta["val_mse_standardized"]*sd**2,device=device_name,hardware_type=str(device),torch=torch.__version__,batch1_ms=(time.perf_counter()-tick)*10,**metrics(y,pred))
    frame_predictions(a.dataset,a.target,a.arm,origins,y,pred).to_csv(out/"prediction.csv.gz",index=False)
    torch.save(net.state_dict(),out/"best.pt");(out/"metrics.json").write_text(json.dumps(meta,indent=2));print({k:v for k,v in meta.items() if k!="validation_curve"},flush=True)
if __name__=="__main__":main()
