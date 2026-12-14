"""Same-device FLOP coverage and robust batch-one timing for fixed models (actual GPU recorded in each result)."""
import csv
from pathlib import Path
import statistics
import time
import torch
from torch.profiler import profile, ProfilerActivity
import neural
import deep
ROOT=Path(__file__).resolve().parent
def run():
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    dev=torch.device('cuda')
    rows=[]
    for arm in ['M1','M2','M3','M4','M5']+deep.NAMES:
        n=7 if arm in ['M1','M3'] else 4
        net=neural.model_factory(ROOT/'source',arm,n,64,100).to(dev).eval()
        x=torch.randn(1,24,n,device=dev)
        with torch.inference_mode():
            for _ in range(20):net.forecast(x)
            torch.cuda.synchronize()
            times=[]
            for i in range(5):
                start=time.perf_counter()
                for _ in range(100):net.forecast(x)
                torch.cuda.synchronize()
                times.append((time.perf_counter()-start)*10)
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],with_flops=True,record_shapes=True) as prof:
                net.forecast(x);torch.cuda.synchronize()
            ops=prof.key_averages();flops=sum(float(op.flops or 0) for op in ops)
        rows.append(dict(variant=arm,features=n-1,d=64,H=100,params=sum(p.numel() for p in net.parameters() if p.requires_grad),
                profiler_covered_flops=round(flops),latency_ms_median=statistics.median(times),
                latency_ms_min=min(times),latency_ms_max=max(times),batch=1,device=torch.cuda.get_device_name(dev)))
        del net;torch.cuda.empty_cache()
    with (ROOT/'output/gpu_profile.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
