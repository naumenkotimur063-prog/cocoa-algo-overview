"""Comparable passive-family simulations, writing reports only."""
from pathlib import Path
import inspect
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/final_analysis_2026-11-05'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import research_ambush_improve as R
from src.session_clock import leader_window,CalendarUnavailable

source=inspect.getsource(R._simulate)
old='same_day = swv(g.D, wait)[i] == g.D[i][:, None]'
new=old+'\n    same_day &= swv(g.M, wait)[i] < g.forced_exit[g.D[i]][:, None]'
assert source.count(old)==1
source=source.replace(old,new)
old='day_end = g.D[f] * g.nm + (LAST_EXIT - DAY0)'
new='day_end = g.D[f] * g.nm + (g.forced_exit[g.D[f]] - DAY0)'
assert source.count(old)==1
source=source.replace(old,new)
namespace=dict(R.__dict__)
exec(compile(source,'<bounded passive simulation>','exec'),namespace)
simulate=namespace['_simulate']
rows=[];coverage=[]
for asset in ['COCOA','COFFEE','ORANGE']:
    g=R.Grid(asset)
    windows=[];valid=[]
    for day in g.days:
        try:
            windows.append(leader_window(asset,day.date()));valid.append(True)
        except CalendarUnavailable:
            windows.append((0,0));valid.append(False)
            coverage.append({'asset':asset,'day':str(day.date()),'reason':'unverified UK/US transition opening'})
    opens=np.array([w[0] for w in windows])
    # Sunset uses the unchanged regular closing time and therefore does not
    # require an opening-time override for those dates.
    closes=g.ice_close
    for family in ['ТИШИНА','ЗАКАТ','ТИШИНА полный выходной']:
        if family=='ЗАКАТ' and asset=='ORANGE':continue
        if family=='ТИШИНА':
            g.forced_exit=opens-1
            lo=np.full(len(g.days),540);hi=opens-60
            day_ok=np.array(valid)
        elif family=='ЗАКАТ':
            g.forced_exit=np.full(len(g.days),1424)
            lo=closes;hi=np.full(len(g.days),1410)
            day_ok=np.ones(len(g.days),dtype=bool)
        else:
            g.forced_exit=np.full(len(g.days),1424)
            lo=np.full(len(g.days),540);hi=np.full(len(g.days),1410)
            day_ok=np.array([d.weekday()>=5 for d in g.days])
        dd=np.clip(g.D,0,None)
        base=(g.D>=0)&(g.M>=lo[dd])&(g.M<hi[dd])&(g.M%5==0)&day_ok[dd]
        # A limit price cannot be set without a known reference.
        idx=np.flatnonzero(base)
        idx=idx[np.isfinite(g.C[idx-1])]
        for period,days in [('before_2026',np.flatnonzero(g.days<R.SPLIT)),
                            ('2026',np.flatnonzero(g.days>=R.SPLIT))]:
            slots=idx[np.isin(g.D[idx],days)]
            with patch.object(R,'_simulate',simulate):
                trades=R.simulate(g,dict(off=1.,wait=60,hold=600,tp=1.,mode='fade',depth=2),slots)
            for selection in ['all_cycles','one_pair']:
                t=trades if selection=='all_cycles' else R.one_contract(trades,slots,60)
                daily=t.groupby('day').net.sum().reindex(days,fill_value=0)
                equity=np.r_[0,daily.cumsum().to_numpy()]
                rows.append({'family':family,'asset':asset,'period':period,'selection':selection,
                    'from_date':str(g.days[days[0]].date()),'to_date':str(g.days[days[-1]].date()),
                    'trades':len(t),'active_days':t.day.nunique(),'mean_pct':t.net.mean(),
                    'win_pct':t.net.gt(0).mean()*100,'sum_pct':t.net.sum(),
                    'drawdown_sum_pct':(equity-np.maximum.accumulate(equity)).min(),
                    'worst_pct':t.net.min()})
                if selection=='one_pair':
                    saved=t.copy();saved['date']=g.days[saved.day].astype(str)
                    saved.to_csv(OUT/f'passive_{family}_{asset}_{period}.csv',index=False)
                    if family=='ТИШИНА':
                        weekday=t[np.array([g.days[d].weekday()<5 for d in t.day])]
                        rows.append({'family':family+' будни','asset':asset,'period':period,'selection':selection,
                            'from_date':str(g.days[days[0]].date()),'to_date':str(g.days[days[-1]].date()),
                            'trades':len(weekday),'active_days':weekday.day.nunique(),'mean_pct':weekday.net.mean(),
                            'win_pct':weekday.net.gt(0).mean()*100,'sum_pct':weekday.net.sum(),
                            'drawdown_sum_pct':np.nan,'worst_pct':weekday.net.min()})
        print(asset,family,'complete',flush=True)
pd.DataFrame(rows).to_csv(OUT/'passive_backtest.csv',index=False)
pd.DataFrame(coverage).to_csv(OUT/'passive_calendar_exclusions.csv',index=False)
(OUT/'passive_method.txt').write_text('In-memory restrictions: fills before forced exit; hard exit window; finite reference. Original project source unmodified. All are historical simulations on frozen front-only caches. Calendar opening exceptions excluded for morning models. Sunset uses regular close; full holidays are not separately reconstructed.\n',encoding='utf8')
print(pd.DataFrame(rows).query("selection=='one_pair'").round(4).to_string(index=False),flush=True)
