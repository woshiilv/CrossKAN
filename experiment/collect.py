"""Validate all forecasts against the reference timestamps and observed loads before aggregating."""
from pathlib import Path
import argparse
import json
from hashlib import sha256
from zipfile import ZipFile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'
FIELDS=['MAE','RMSE','MAPE_nonzero','R2','params','epochs','best_epoch','training_seconds','batch1_ms','peak_allocated_MiB']
def unpack(zpath):
    with ZipFile(zpath) as z:
        if z.testzip() is not None:raise ValueError(f'Invalid result archive {zpath}')
        for info in z.infolist():
            p=Path(info.filename)
            if p.is_absolute() or '..' in p.parts or info.is_dir():continue
            if info.filename in ['sweep.log','stages.log','pilot.log','monitor.log']:
                (OUT/p.name).write_bytes(z.read(info));continue
            if info.filename.startswith(('output/neural/','output/grid_models/','output/optimizer_models/','output/winter_models/','output/searches/')) or info.filename in ['output/gpu_environment.json','output/preflight.log','output/gpu_profile.csv']:
                z.extract(info,ROOT)
def validate():
    raw=pd.read_csv(OUT/'baseline_predictions.csv.gz',parse_dates=['origin'])
    refs={(ds,t):g for (ds,t),g in raw[raw.model=='Ridge-ARX'].groupby(['dataset','target'],sort=False)}
    screen=pd.read_csv(OUT/'screen.csv')
    winter_features=None
    if (OUT/'winter_screen.csv').exists():
        early=pd.read_csv(OUT/'winter_screen.csv')
        winter_features=early.loc[early.selected,'feature'].tolist()
    rows=[];errors=[]
    for family in ['neural','grid_models','optimizer_models','winter_models']:
        for mpath in sorted((OUT/family).rglob('metrics.json')):
            m=json.loads(mpath.read_text())
            ds,t=m['dataset'],m['target']
            arm,seed=m['arm'],m['seed']
            if mpath.parent.name!=f'{ds}_{t}_{arm}_s{seed}_e50' or seed not in {42,101,203,307,409,503,607,709,811,907}:
                raise ValueError(f'Folder and run identity disagree in {mpath}')
            curve=m['validation_curve']
            if (not 1<=m['best_epoch']<=m['epochs']<=50 or len(curve)!=m['epochs']
                    or m['best_epoch']!=int(np.argmin(curve))+1
                    or not np.isclose(min(curve),m['val_mse_standardized'],rtol=1e-10,atol=1e-14)):
                raise ValueError(f'Checkpoint selection and validation history disagree in {mpath}')
            scores=screen[(screen.dataset==ds)&(screen.target==t)]
            features=scores.sort_values('score',ascending=False).feature.tolist() if arm in {'M1','M3'} else scores.loc[scores.selected,'feature'].tolist()
            if family=='winter_models':features=winter_features
            if m['features']!=features:raise ValueError(f'Input feature provenance mismatch in {mpath}')
            cfg=dict(learning_rate=.0001,dimension=64,width=100)
            selected=None
            if family=='grid_models':
                selected=OUT/'searches'/f'{ds}_{t}_{arm}_grid_42'/'best.json'
            if family=='optimizer_models':
                method=mpath.parent.parent.name
                search_seed=seed if (ds,t)==('ASU','electricity') else 42
                selected=OUT/'searches'/f'{ds}_{t}_M5_{method}_{search_seed}'/'best.json'
            if selected is not None:cfg=json.loads(selected.read_text())
            if any(m[k]!=cfg[k] for k in ['learning_rate','dimension','width']):
                raise ValueError(f'Fit configuration differs from its search record in {mpath}')
            variant=(mpath.parent.parent.name if family=='optimizer_models' else arm)
            if family == 'winter_models':
                variant = mpath.parent.parent.name + '_' + m['arm']
            ref=refs[ds,t]
            p=pd.read_csv(mpath.parent/'prediction.csv.gz',parse_dates=['origin'])
            if not (p.dataset.eq(ds).all() and p.target.eq(t).all() and p.model.eq(m['arm']).all()
                    and np.array_equal(p.origin,ref.origin) and np.array_equal(p.lead,ref.lead)
                    and np.allclose(p.actual,ref.actual,atol=1e-10,rtol=1e-14) and np.isfinite(p.forecast).all()):
                raise ValueError(f'Origin, lead or ground-truth mismatch in {mpath}')
            e=p.forecast.to_numpy()-p.actual.to_numpy()
            z=p.actual.to_numpy()!=0
            calc=dict(MAE=abs(e).mean(),RMSE=np.sqrt((e*e).mean()),nonzero_n=int(z.sum()),
                      MAPE_nonzero=(100*abs(e[z]/p.actual.to_numpy()[z]).mean() if z.any() else None),
                      R2=1-(e*e).sum()/((p.actual-p.actual.mean())**2).sum())
            for k,v in calc.items():
                if k in m and m[k] is not None and not np.isclose(v,m[k],rtol=1e-7,atol=1e-10):
                    raise ValueError(f'{mpath} {k}: {v} versus {m[k]}')
            m.update(calc)
            out={k:v for k,v in m.items() if k not in ['validation_curve','features']}
            out.update(family=family,variant=variant,features='|'.join(m['features']),n_origins=len(p)//4,
                       prediction_file=str((mpath.parent/'prediction.csv.gz').relative_to(OUT)))
            rows.append(out)
            if t=='hotwater' and ds=='BDG2':
                for label,mask in [('zero',~z),('active',z)]:
                    errors.append(dict(family=family,variant=variant,seed=m['seed'],regime=label,n=int(mask.sum()),
                                       MAE=float(abs(e[mask]).mean()),RMSE=float(np.sqrt(np.square(e[mask]).mean()))))
    df=pd.DataFrame(rows)
    if df.empty:return
    keys=['family','dataset','target','variant']
    if df.duplicated(keys+['seed']).any():raise ValueError('Duplicate run key')
    df.to_csv(OUT/'verified_runs.csv',index=False)
    agg=df.groupby(keys)[FIELDS].agg(['mean','std','count'])
    agg.columns=['_'.join(v) for v in agg];agg.reset_index().to_csv(OUT/'performance.csv',index=False)
    cost_fields=['training_seconds','batch1_ms','peak_allocated_MiB','params','epochs','best_epoch']
    device_costs=df.groupby(keys+['device'])[cost_fields].agg(['mean','std','count'])
    device_costs.columns=['_'.join(v) for v in device_costs.columns]
    device_costs.reset_index().to_csv(OUT/'cost_by_device.csv',index=False)
    pd.DataFrame(errors).to_csv(OUT/'fox_heating_regimes.csv',index=False)
    records=[]
    original_env=OUT/'gpu_environment.json'
    original_device=json.loads(original_env.read_text())['gpu'].split(',')[0].strip() if original_env.is_file() else None
    for j in sorted((OUT/'searches').rglob('evaluations')):
        meta=j.parent.name.rsplit('_',2)
        ds,target,*arm=meta[0].split('_')
        acc=float('inf');elapsed=0.
        for f in sorted(j.glob('*.json')):
            trial=json.loads(f.read_text());acc=min(acc,trial['validation_mse']);elapsed+=trial['training_seconds']
            device=trial.get('device')
            device_source='candidate record' if device else 'unrecorded'
            if not device and j.parent.name=='ASU_electricity_M5_ALA_42' and original_device:
                device=original_device
                device_source='original runtime environment'
            records.append(dict(dataset=ds,target=target,arm='_'.join(arm),method=meta[1],seed=int(meta[2]),
                    evaluation=trial['index'],device=device,device_source=device_source,learning_rate=trial['learning_rate'],dimension=trial['dimension'],
                    width=trial['width'],epochs=trial['epochs'],validation_mse=trial['validation_mse'],
                    best_so_far=acc,cumulative_fit_seconds=elapsed))
    if records:pd.DataFrame(records).to_csv(OUT/'search_trace.csv',index=False)
    print(df.groupby('family').size().to_dict(),'validated',len(records),'search fits')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('archives',nargs='*',type=Path);args=ap.parse_args()
    for p in args.archives:unpack(p)
    validate()
