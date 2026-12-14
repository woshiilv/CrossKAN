"""Compare on-disk evidence with the declared protocol before releasing the final tables."""
import csv
import itertools
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'
DATASETS=['ASU','BDG2']
TARGETS=['electricity','hotwater','chilledwater']
SEEDS=[42,101,203,307,409,503,607,709,811,907]
METHODS=['ALA','SSA','RIME','WOA','PSO','CPO']
GRID=['DLinear','iTransformer','PatchTST','Transformer','Informer','Nonstationary_Transformer','FEDformer','TimesNet','M2','M4','M5']


def enumerate_plan():
    for ds,target in itertools.product(DATASETS,TARGETS):
        for arm in ['M1','M2','M3','M4','M5']:
            for seed in SEEDS:
                yield 'fixed',f'neural/{ds}_{target}_{arm}_s{seed}_e50',1
        for arm in GRID:
            yield 'grid_search',f'searches/{ds}_{target}_{arm}_grid_42',2 if arm=='DLinear' else 4
            for seed in SEEDS:
                yield 'grid_test',f'grid_models/{ds}_{target}_{arm}_s{seed}_e50',1
        methods=METHODS if (ds,target)==('ASU','electricity') else ['ALA']
        for method in methods:
            search_seeds=SEEDS if (ds,target)==('ASU','electricity') else [42]
            for seed in search_seeds:
                yield 'population_search',f'searches/{ds}_{target}_M5_{method}_{seed}',300
            for seed in SEEDS:
                yield 'optimized_test',f'optimizer_models/{method}/{ds}_{target}_M6_s{seed}_e50',1
    for season,arm,seed in itertools.product(['summer','winter'],['M2','M4','M5'],SEEDS):
        yield 'season_test',f'winter_models/{season}/BDG2_hotwater_{arm}_s{seed}_e50',1


def main():
    plan=list(enumerate_plan())
    rows=[]
    verified=set()
    if (OUT/'verified_runs.csv').exists():
        with (OUT/'verified_runs.csv').open() as f:
            verified={str(Path(r['prediction_file']).parent) for r in csv.DictReader(f)}
    for kind,folder,expected in plan:
        loc=OUT/folder
        if kind.endswith('search'):
            files=sorted((loc/'evaluations').glob('*.json'))
            saved=len(files)
            complete=False
            if saved==expected and (loc/'best.json').exists():
                best=json.loads((loc/'best.json').read_text())
                trials=[json.loads(p.read_text()) for p in files]
                complete=(best['n_evaluations']==expected and [r['index'] for r in trials]==list(range(1,expected+1))
                          and len({r['fingerprint'] for r in trials})==1
                          and all(math.isfinite(r['validation_mse']) and r['training_seconds']>0 for r in trials)
                          and min(r['validation_mse'] for r in trials)==best['best_validation_mse']
                          and any(r['validation_mse']==best['best_validation_mse'] and
                                  all(r[k]==best[k] for k in ('learning_rate','dimension','width')) for r in trials))
        else:
            saved=int((loc/'metrics.json').exists() and (loc/'prediction.csv.gz').exists())
            complete=bool(saved and folder in verified)
        rows.append(dict(kind=kind,folder=folder,expected=expected,saved=saved,verified=complete))
    with (OUT/'completion_ledger.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for kind in dict.fromkeys(r['kind'] for r in rows):
        sub=[r for r in rows if r['kind']==kind]
        print(kind,sum(x['verified'] for x in sub),'/',len(sub),'groups;',
              sum(x['saved'] for x in sub),'/',sum(x['expected'] for x in sub),'entries')
    gpu=OUT/'gpu_profile.csv'
    profile=False
    if gpu.exists():
        with gpu.open() as f:measurements=list(csv.DictReader(f))
        profile=(len(measurements)==13 and {r['variant'] for r in measurements}==set(['M1','M2','M3','M4','M5']+GRID[:8])
                 and len({r['device'] for r in measurements})==1 and all(r['device'] for r in measurements)
                 and all(int(r['params'])>0 and int(r['batch'])==1 and
                         0<float(r['latency_ms_min'])<=float(r['latency_ms_median'])<=float(r['latency_ms_max'])
                         for r in measurements))
    print('Single-device GPU profile',profile)
    if not (profile and all(x['verified'] for x in rows)):
        return 3
    return 0
if __name__=='__main__':raise SystemExit(main())
