"""Scenario stress: resample minute OHLC day shapes and re-run the signal engine."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research_lab_v3 import replay_v3 as replay_v2,MODELS
from reports.run_variant_experiments import blocks,metrics
OUT=ROOT/'reports/lab_v3_2026-11-18';rng=np.random.default_rng(18112027)
rows=[];regimes={'block5':(5,1.,False),'iid_days':(1,1.,False),'high_vol':(5,1.8,False),'random_sign':(5,1.,True)}
for asset in ['COFFEE','COCOA','ORANGE']:
    raw=pd.read_parquet(ROOT/f'data/cache/{asset}_m1_front_ext.parquet')
    good=(raw.low>0)&(raw.high>=raw[['open','low','close']].max(axis=1))&(raw.low<=raw[['open','close']].min(axis=1))&(raw.volume>=0)
    raw=raw[good];templates=[]
    for date,b in raw.groupby(raw.begin.dt.normalize()):
        if date.weekday()>=5 or len(b)<100:continue
        b=b.sort_values('begin');b=b[b.volume>0]
        if len(b)<100:continue
        templates.append((b.begin.dt.hour.to_numpy()*60+b.begin.dt.minute.to_numpy(),np.log(b[['open','high','low','close']].to_numpy()/b.open.iloc[0]),b.volume.to_numpy()))
    for regime,(L,scale,flip) in regimes.items():
        for path in range(6):
            ids=blocks(rng,len(templates),1,90,L)[0];frames=[];base={'COFFEE':3.,'COCOA':450.,'ORANGE':1.5}[asset]
            dates=pd.bdate_range('2025-06-02',periods=90)
            for date,idx in zip(dates,ids):
                minute,z,v=templates[idx];sign=rng.choice([-1,1]) if flip else 1
                q=base*np.exp(z*scale*sign)
                if sign<0:q[:,[1,2]]=q[:,[2,1]]
                frames.append(pd.DataFrame(dict(begin=date+pd.to_timedelta(minute,unit='m'),secid='SYNTH',open=q[:,0],high=q[:,1],low=q[:,2],close=q[:,3],volume=v)))
                base=q[-1,3]
            t,_=replay_v2(pd.concat(frames,ignore_index=True),asset)
            for m in MODELS:
                if m.asset!=asset:continue
                u=t[(t.key==m.key)&(t.date>=str(dates[30].date()))]
                rows.append(dict(key=m.key,asset=asset,regime=regime,path=path,**metrics(u,dates[30],dates[-1])))
        print(asset,regime,'done',flush=True)
r=pd.DataFrame(rows);r.to_csv(OUT/'synthetic_paths.csv',index=False)
s=r.groupby(['key','asset','regime']).agg(paths=('path','count'),mean_sum_pct=('sum_pct','mean'),min_sum_pct=('sum_pct','min'),max_sum_pct=('sum_pct','max'),worst_dd_pct=('dd_pct','min'),mean_trades=('trades','mean'),stale_proxy_exits=('stale_proxy_exits','sum')).reset_index()
s.to_csv(OUT/'synthetic_summary.csv',index=False)
(OUT/'synthetic_protocol.json').write_text(json.dumps(dict(seed=18112027,paths_per_regime_asset=6,days=90,warmup_days=30,regimes=regimes,warning='Scenario stress, not calibrated probabilities. Intraday shapes and volumes resampled jointly. Overnight gaps omitted, prices rebased continuously, weekdays only, fixed ticks, copied historical day shapes. Prior observed sample has been reused. Low path count is exploratory.'),indent=2),encoding='utf8')
