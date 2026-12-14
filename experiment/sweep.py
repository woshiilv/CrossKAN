import json,sys,time,traceback,itertools
from pathlib import Path
import neural
root=Path(__file__).resolve().parent
seeds=neural.SEEDS
for seed,ds,t in itertools.product(seeds,['ASU','BDG2'],neural.TARGETS):
    for arm in ['M2','M4','M5','M1','M3']:
        result=root/'output'/'neural'/f'{ds}_{t}_{arm}_s{seed}_e50'/'metrics.json'
        if result.exists():continue
        sys.argv=['neural.py','--source',str(root/'source'),'--dataset',ds,'--target',t,'--arm',arm,'--seed',str(seed)]
        try:neural.main()
        except Exception:
            traceback.print_exc();sys.exit(1)
