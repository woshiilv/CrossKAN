from pathlib import Path
import argparse,csv
from neural import model_factory
p=argparse.ArgumentParser();p.add_argument('--source',required=True);a=p.parse_args()
out=Path(__file__).resolve().parent/'output'/'model_counts.csv'
with out.open('w') as f:
    w=csv.writer(f);w.writerow(['arm','features','block','parameters'])
    for arm in ['M1','M2','M3','M4','M5']:
        n=7 if arm in ['M1','M3'] else 4
        net=model_factory(a.source,arm,n,64,100)
        w.writerow([arm,n-1,{'M1':'Identity','M2':'Identity','M3':'Cubic spline','M4':'SiLU MLP','M5':'Cubic spline'}[arm],sum(v.numel() for v in net.parameters() if v.requires_grad)])
