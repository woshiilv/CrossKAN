"""Reconstruct the public Fox data independently of the study's private campus archive."""
from pathlib import Path
import argparse, hashlib
import pandas as pd
from benchmark import TARGETS
BUILDING = "Fox_lodging_Stephen"
REV = '9b97ccbe90096aff42ed4fd6493bf7ae692d7118'
EXPECTED = 'c3133e6294efa3ccd509efd3aef3f7a68f989aa7e538770b4317a0317c8dd712'
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--meter-cache',type=Path,help='Optional three single-building raw meter files with timestamp and meter-name columns')
    ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'inputs/BDG2.csv')
    a=ap.parse_args()
    series=[]
    for k in TARGETS:
        if a.meter_cache:
            d=pd.read_csv(a.meter_cache/(k+'.csv'),float_precision='round_trip')
        else:
            url=f'https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/{REV}/data/meters/raw/{k}.csv'
            d=pd.read_csv(url,usecols=['timestamp',BUILDING],float_precision='round_trip').rename(columns={BUILDING:k})
        d['timestamp']=pd.to_datetime(d.timestamp)
        series.append(d.set_index('timestamp')[[k]])
    b=pd.concat(series,axis=1)
    assert len(b)==17544 and b.index.is_unique
    raw=b.to_csv().encode()
    digest=hashlib.sha256(raw).hexdigest()
    if digest!=EXPECTED:raise ValueError('Input checksum mismatch: '+digest)
    a.out.parent.mkdir(exist_ok=True,parents=True);a.out.write_bytes(raw);print(BUILDING,digest)
