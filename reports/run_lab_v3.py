"""Frozen research batch; reused historical evaluation, never prospective forward."""
from pathlib import Path
import sys,json,hashlib
from datetime import datetime,timezone
from dataclasses import asdict
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research_lab_v3 import MODELS,PARAMETERS,digest,replay_v3 as replay_v2
from src.research_variants import RULES,replay,normalize
from reports.run_variant_experiments import metrics,blocks,holm
OUT=ROOT/'reports/lab_v3_2026-11-18';OUT.mkdir(exist_ok=True)
protocol=dict(frozen_at=datetime.now(timezone.utc).isoformat(),hash=digest(),parameters=PARAMETERS,models=[asdict(m) for m in MODELS],seed=18112026,bootstrap_paths=2000,blocks=[5,20],splits=['all','pre2026','2026H1','2026H2','recent_2026-09-21_to_2026-11-17'],warning='All historical periods have been inspected/reused in previous research. None is untouched OOS. No live deployment.',benchmarks=dict(COFFEE='cf_hybrid',COCOA='cc_early',ORANGE='oj_orb'))
p=OUT/'protocol.json'
if p.exists():assert json.loads(p.read_text(encoding='utf8'))['hash']==digest()
else:p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf8')
names={r.key:r.name for r in RULES}|{m.key:m.name for m in MODELS}
metrics_rows=[];bootstrap=[];stress=[];sensitivity=[];alltrades=[];calendar=[];sources=[]
rng=np.random.default_rng(18112026)
datasets=[]
for asset in ['COFFEE','COCOA','ORANGE']:
    datasets.append((asset,'archive',ROOT/f'data/cache/{asset}_m1_front_ext.parquet'))
    datasets.append((asset,'recent',ROOT/f'reports/recovered_2026-11-18/{asset}_policy_roll.parquet'))
datasets.append(('COCOA','causal_history',ROOT/'reports/variant_experiments_2026-11-05/COCOA_history_causal.parquet'))
for asset,source,path in datasets:
    b=pd.read_parquet(path)
    ok=(b.low>0)&(b.high>=b[['open','close','low']].max(axis=1))&(b.low<=b[['open','close']].min(axis=1))&(b.volume>=0)
    b[~ok].to_csv(OUT/f'excluded_{asset}_{source}.csv',index=False);b=normalize(b[ok])
    sources.append(dict(asset=asset,source=source,path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=len(b),excluded=int((~ok).sum())))
    new,a=replay_v2(b,asset);base,_=replay(b,asset)
    a['asset']=asset;a['source']=source;calendar.append(a)
    t=pd.concat([base,new],ignore_index=True);t['asset']=asset;t['source']=source;alltrades.append(t)
    lo=b.begin.min().normalize();hi=b.begin.max().normalize()
    periods=[('all',lo,hi),('pre2026',lo,min(hi,pd.Timestamp('2025-12-31'))),('2026H1',max(lo,pd.Timestamp('2026-01-01')),min(hi,pd.Timestamp('2026-06-30'))),('2026H2',max(lo,pd.Timestamp('2026-07-01')),hi)] if source!='recent' else [('recent',pd.Timestamp('2026-09-21'),hi),('recovery',pd.Timestamp('2026-11-11'),hi)]
    models=[m for m in MODELS if m.asset==asset]
    keys=[r.key for r in RULES if r.asset==asset and not(r.book or r.quotes or r.news)]+[m.key for m in models]
    for period,left,right in periods:
        if left>right:continue
        for key in keys:
            u=t[(t.key==key)&(t.date>=str(left.date()))&(t.date<=str(right.date()))]
            row=dict(key=key,name=names[key],asset=asset,source=source,period=period,from_date=str(left.date()),to_date=str(right.date()),**metrics(u,left,right));metrics_rows.append(row)
    left=pd.Timestamp('2026-09-21') if source=='recent' else lo
    idx=pd.date_range(left,hi)
    daily=t[t.status.eq('closed')].pivot_table(index='date',columns='key',values='net',aggfunc='sum');daily.index=pd.to_datetime(daily.index);daily=daily.reindex(idx).fillna(0.)
    baseline=protocol['benchmarks'][asset]
    y=daily[baseline].to_numpy() if baseline in daily else np.zeros(len(idx))
    for m in models:
        u=t[(t.key==m.key)&(t.date>=str(left.date()))&t.status.eq('closed')]
        x=daily[m.key].to_numpy() if m.key in daily else np.zeros(len(idx))
        for cost in [0,.1,.25]:
            z=u.copy();z['net']=z.net-cost
            stress.append(dict(key=m.key,source=source,extra_cost_pct=cost,**metrics(z,left,hi)))
        for L in [5,20]:
            ids=blocks(rng,len(x),2000,len(x),L)
            samples=x[ids].sum(axis=1);delta=x-y;diff=delta[ids].mean(axis=1)
            centered=(delta-delta.mean())[ids].mean(axis=1)
            bootstrap.append(dict(key=m.key,source=source,block=L,trades=len(u),sum_ci_low=np.quantile(samples,.025),sum_ci_high=np.quantile(samples,.975),positive_fraction=float((samples>0).mean()),benchmark=baseline,daily_difference=delta.mean(),diff_ci_low=np.quantile(diff,.025),diff_ci_high=np.quantile(diff,.975),p_one_sided=(1+int((centered>=delta.mean()).sum()))/2001))
    # Execution sensitivity: preserve unresolved rows, never silently delete.
    strict,_=replay_v2(b,asset,strict=True)
    for m in models:
        u=strict[(strict.key==m.key)&(strict.date>=str(left.date()))]
        stress.append(dict(key=m.key,source=source,extra_cost_pct=0,execution='strict_exit',**metrics(u,left,hi)))
    for threshold in [.8,1.2]:
        alt,_=replay_v2(b,asset,threshold=threshold)
        for m in models:
            u=alt[(alt.key==m.key)&(alt.date>=str(left.date()))]
            sensitivity.append(dict(key=m.key,source=source,threshold=threshold,**metrics(u,left,hi)))
    print(asset,source,'done',flush=True)
pd.DataFrame(metrics_rows).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
boot=pd.DataFrame(bootstrap);boot['p_holm_all']=holm(boot.p_one_sided);boot.to_csv(OUT/'bootstrap.csv',index=False)
pd.DataFrame(stress).to_csv(OUT/'stress.csv',index=False)
pd.DataFrame(sensitivity).to_csv(OUT/'parameter_sensitivity.csv',index=False)
pd.concat(alltrades,ignore_index=True).to_csv(OUT/'trades.csv',index=False)
pd.concat(calendar,ignore_index=True).to_csv(OUT/'calendar_skips.csv',index=False)
pd.DataFrame(sources).to_csv(OUT/'sources.csv',index=False)
print('Completed',len(MODELS),'new models;',len(boot),'paired tests; min adjusted p',boot.p_holm_all.min())
