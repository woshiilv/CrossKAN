"""Validation-only searches, followed by held-out forecasts. Every completed FE is restartable."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import pandas as pd
import torch
import deep
import neural
import optimizers

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'
SRC=ROOT/'source'
TASKS=list(itertools.product(['ASU','BDG2'],neural.TARGETS))
SEEDS=neural.SEEDS
DEVICE=torch.device('cuda')

def write_json(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def fixed_fit(ds,target,arm,seed,folder,config=None):
    dest=OUT/folder/f'{ds}_{target}_{arm}_s{seed}_e50'
    if (dest/'metrics.json').exists() and (dest/'prediction.csv.gz').exists():
        return
    args=['neural.py','--source',str(SRC),'--dataset',ds,'--target',target,'--arm',arm,
          '--seed',str(seed),'--out',str(OUT/folder)]
    if config:
        args+=['--config',str(config)]
    sys.argv=args
    neural.main()

def folds(ds,target,arm):
    scores=pd.read_csv(OUT/'screen.csv')
    scores=scores[(scores.dataset==ds)&(scores.target==target)]
    fs=scores[scores.selected].feature.tolist()
    return neural.split_arrays(ds,target,fs,False)

def same_proposal(current, stored):
    """Allow platform-level floating-point roundoff only when training inputs agree."""
    a=np.asarray(current,dtype=np.float64)
    b=np.asarray(stored,dtype=np.float64)
    if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([a,b]).all():
        return False
    relative_bound=1.e-13*np.maximum(np.abs(a),np.abs(b))
    return (np.all(np.abs(a-b)<=relative_bound) and np.float32(a[0])==np.float32(b[0])
            and np.array_equal(np.rint(a[1:]),np.rint(b[1:])))

def search(ds,target,method,seed,arm='M5'):
    is_grid=(method=='grid')
    folder=OUT/'searches'/f'{ds}_{target}_{arm}_{method}_{seed}'
    folder.mkdir(parents=True,exist_ok=True)
    best_path=folder/'best.json'
    if best_path.exists():
        return best_path
    arrays,mu,sd=folds(ds,target,arm)
    fingerprint=hashlib.sha256()
    for x,y,_,_ in arrays:
        fingerprint.update(x.numpy().tobytes())
        fingerprint.update(y.numpy().tobytes())
    fingerprint.update((ROOT/'neural.py').read_bytes())
    fingerprint.update((ROOT/'optimizers.py').read_bytes())
    fingerprint.update((ROOT/'search.py').read_bytes())
    fingerprint.update((ROOT/'deep.py').read_bytes())
    fingerprint=fingerprint.hexdigest()
    start=time.perf_counter()
    position=0
    journal=folder/'evaluations'
    journal.mkdir(exist_ok=True)
    candidates=[]
    def objective(v):
        nonlocal position
        position+=1
        dest=journal/f'{position:04}.json'
        lr,dim,width=float(v[0]),int(np.rint(v[1])),int(np.rint(v[2]))
        if dest.exists():
            rec=json.loads(dest.read_text())
            if rec['fingerprint']!=fingerprint or not same_proposal(v,rec['proposal']):
                raise RuntimeError(f'Search replay mismatch at {dest}')
        else:
            net,rec=neural.fit(SRC,arm,arrays,seed,lr,dim,width,50,DEVICE)
            del net
            rec.update(index=position,proposal=np.asarray(v).tolist(),fingerprint=fingerprint,
                       device=torch.cuda.get_device_name(DEVICE), torch=str(torch.__version__),
                       validation_mse=rec['val_mse_standardized']*sd**2)
            write_json(dest,rec)
        candidates.append(rec)
        return rec['validation_mse']
    if is_grid:
        # Identical learning-rate/dimension grid for nonlinear models. DLinear only uses the learning rate.
        for lr,dim in itertools.product([.0001,.001], [64] if arm=='DLinear' else [32,64]):
            objective([lr,dim,100])
        best=min(candidates,key=lambda x:x['validation_mse'])
        cfg={k:best[k] for k in ['learning_rate','dimension','width']}
        cfg.update(best_validation_mse=best['validation_mse'],n_evaluations=position)
    else:
        cfg=optimizers.run(method,objective,seed,300)
    cfg.update(dataset=ds,target=target,arm=arm,source='validation',optimizer=method,search_seed=seed,
               candidate_training_seconds=sum(r['training_seconds'] for r in candidates),
               last_invocation_wall_seconds=time.perf_counter()-start,device=torch.cuda.get_device_name(DEVICE))
    write_json(best_path,cfg)
    print('SEARCH COMPLETE',folder.name,cfg,flush=True)
    return best_path

def jobs():
    # Visit each requested family early. Per-task/optimizer folders retain partial work after interruption.
    for ds,target in TASKS:
        cfg=search(ds,target,'ALA',42)
        for seed in ([42] if (ds,target)==TASKS[0] else SEEDS):
            yield (ds,target,'M6',seed,'optimizer_models/ALA',cfg)
        for arm in deep.NAMES+['M2','M4','M5']:
            cfg=search(ds,target,'grid',42,arm)
            for seed in SEEDS:
                yield (ds,target,arm,seed,'grid_models',cfg)
    ds,target=TASKS[0]
    for seed in SEEDS:
        for method in optimizers.NAMES:
            cfg=search(ds,target,method,seed)
            yield (ds,target,'M6',seed,'optimizer_models/'+method,cfg)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--wait-pid',type=int,default=None)
    a=ap.parse_args()
    if a.wait_pid:
        while True:
            try:
                os.kill(a.wait_pid,0)
                # A zombie no longer trains.
                stat=Path(f'/proc/{a.wait_pid}/stat')
                if stat.exists() and stat.read_text().split(') ')[1].startswith('Z'):
                    break
            except ProcessLookupError:
                break
            time.sleep(10)
    torch.set_num_threads(2)
    for job in jobs():
        fixed_fit(*job)
    print('ALL STAGES COMPLETE',flush=True)
