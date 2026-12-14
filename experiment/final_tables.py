"""Generate release tables from the verified runs when every planned comparison is present."""
from pathlib import Path
import json
import pandas as pd

import completeness

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'output'
PUB=OUT/'tables'


def build():
    if completeness.main()!=0:
        raise SystemExit('Full experiment evidence is still pending.')
    PUB.mkdir(exist_ok=True)
    runs=pd.read_csv(OUT/'verified_runs.csv')
    base=pd.read_csv(OUT/'baselines.csv')
    evals=pd.read_csv(OUT/'search_trace.csv')
    fixed=runs[runs.family=='neural'].copy()
    ala=runs[(runs.family=='optimizer_models')&(runs.variant=='ALA')].copy()
    ala['variant']='M6'
    arms=pd.concat([fixed,ala],ignore_index=True)
    scores=['MAE','RMSE','MAPE_nonzero','R2']
    def scoring(data,keys,name):
        g=data.groupby(keys)[scores].agg(['mean','std','count'])
        g.columns=['_'.join(k) for k in g.columns]
        g.reset_index().to_csv(PUB/name,index=False)
        return g.reset_index()
    scoring(arms,['dataset','target','variant'],'01_消融结果.csv')
    tuning=[]
    for loc in sorted((OUT/'searches').glob('*/best.json')):
        cfg=json.loads(loc.read_text())
        hist=evals[(evals.dataset==cfg['dataset'])&(evals.target==cfg['target'])&
                   (evals.arm==cfg['arm'])&(evals.method==cfg['optimizer'])&(evals.seed==cfg['search_seed'])]
        if len(hist)!=cfg['n_evaluations']:raise ValueError(loc)
        lowest=hist.validation_mse.min()
        cfg.update(first_best_evaluation=int(hist.loc[hist.validation_mse.idxmin(),'evaluation']),
                   tied_at_minimum=int(hist.validation_mse.eq(lowest).sum()),
                   distinct_validation_losses=int(hist.validation_mse.nunique()),
                   fit_hours=hist.cumulative_fit_seconds.max()/3600)
        tuning.append(cfg)
    configs=pd.DataFrame(tuning)
    configs.to_csv(PUB/'02_验证集最优配置及搜索成本.csv',index=False)
    subset=runs[(runs.dataset=='ASU')&(runs.target=='electricity')&(runs.family=='optimizer_models')]
    optim=scoring(subset,['variant'],'03_优化器测试集比较.csv')
    val=configs[(configs.dataset=='ASU')&(configs.target=='electricity')&(configs.optimizer!='grid')]
    if set(val.groupby('optimizer').size())!={10}:raise ValueError('Incomplete optimizer seed matrix')
    val.groupby('optimizer')[['best_validation_mse','fit_hours','first_best_evaluation']].agg(['mean','std','min','max']).to_csv(PUB/'04_优化器验证与耗时.csv')
    compare=pd.concat([runs[runs.family=='grid_models'],ala],ignore_index=True)
    bm=scoring(compare,['dataset','target','variant'],'05_神经网络横向比较.csv')
    base.to_csv(PUB/'06_统计基准.csv',index=False)
    season=runs[runs.family=='winter_models'].copy()
    scoring(season,['season','arm'],'07_冬夏验证敏感性.csv')
    for name,dest in [('paired_neural.csv','08_配对差值与置信区间.csv'),
                      ('paired_DM.csv','09_各步长DM检验及Holm校正.csv'),
                      ('cost_by_device.csv','10_实测训练耗时与显存.csv'),
                      ('gpu_profile.csv','11_同卡模型成本.csv'),
                      ('fox_heating_regimes.csv','12_Fox供热零值与活动时段.csv'),
                      ('fox_heating_flat_history.csv','13_Fox供热启动分析.csv'),
                      ('completion_ledger.csv','14_实验核验清单.csv')]:
        (PUB/dest).write_bytes((OUT/name).read_bytes())
    return PUB

if __name__=='__main__':print(build())
