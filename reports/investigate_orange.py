"""Compare existing Orange experiments without editing sources or trading settings."""
from pathlib import Path
import heapq
import inspect
import sys
from unittest.mock import patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/all_strategies_2026-11-04'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import research_ambush_improve as R
from src.session_clock import leader_window


def limited_rows(frame,capacity,phase=0):
    keep=[]
    for day,g in frame.groupby('day'):
        busy=[]
        for idx,r in g.sort_values('slot_at').iterrows():
            start=pd.Timestamp(r.slot_at)
            if start.hour*60+start.minute < 540+phase:
                continue
            while busy and busy[0] <= start:
                heapq.heappop(busy)
            if len(busy)>=capacity:
                continue
            keep.append(idx)
            end=pd.Timestamp(r.exit_at) if r.side and pd.notna(r.exit_at) else start+pd.Timedelta(minutes=60)
            heapq.heappush(busy,end)
    return frame.loc[keep]


capacity=[]
for label,path in [('server_journal',ROOT/'reports/prospects_2026-11-04/data/dusk_morning_journal.csv'),
                   ('bounded_rebuild',ROOT/'reports/repaired_2026-11-04/dusk_morning_rebuilt_20261104_final.csv')]:
    d=pd.read_csv(path)
    d=d[(d.asset=='ORANGE')&(d.day<='2026-11-03')]
    for k in [1,2,3,5,10,10000]:
        chosen=limited_rows(d,k)
        t=chosen[chosen.side.ne(0)&chosen.pnl_rub.notna()]
        capacity.append({'source':label,'capacity_pairs':k,'trades':len(t),'days_with_trades':t.day.nunique(),
                         'rub':t.pnl_rub.sum(),'mean_pct':t.pnl_pct.mean(),
                         'observed_trades':int(t['mode'].eq('shadow').sum()),
                         'observed_rub':t.loc[t['mode'].eq('shadow'),'pnl_rub'].sum()})
    for phase in range(0,60,5):
        chosen=limited_rows(d,1,phase)
        t=chosen[chosen.side.ne(0)&chosen.pnl_rub.notna()]
        capacity.append({'source':label,'capacity_pairs':1,'phase_minutes':phase,
                         'trades':len(t),'days_with_trades':t.day.nunique(),'rub':t.pnl_rub.sum(),'mean_pct':t.pnl_pct.mean()})
pd.DataFrame(capacity).to_csv(OUT/'orange_capacity.csv',index=False)
print('CAPACITY\n',pd.DataFrame(capacity).head(6).round(3).to_string(index=False),flush=True)

g=R.Grid('ORANGE')
open_minutes=np.array([leader_window('ORANGE',d.date())[0] for d in g.days])
g.open_msk=open_minutes
print('HISTORY',g.days.min(),g.days.max(),'days',len(g.days),flush=True)
original_source=inspect.getsource(R._simulate)
needle='day_end = g.D[f] * g.nm + (LAST_EXIT - DAY0)'
assert original_source.count(needle)==1
namespace=dict(R.__dict__)
bounded_source=original_source.replace(needle,'day_end = g.D[f] * g.nm + (g.open_msk[g.D[f]] - 1 - DAY0)')
exec(compile(bounded_source,'<in-memory bounded Orange exit>','exec'),namespace)
bounded_simulate=namespace['_simulate']
(OUT/'orange_exit_comparison.txt').write_text('Only in-memory change; project source unmodified:\n'+needle+'\n=>\n'+'day_end = g.D[f] * g.nm + (g.open_msk[g.D[f]] - 1 - DAY0)\n',encoding='utf8')
rows=[]
for period,days in [('before_2026',np.flatnonzero(g.days<R.SPLIT)),('2026',np.flatnonzero(g.days>=R.SPLIT))]:
    dd=np.clip(g.D,0,None)
    slots=np.flatnonzero((g.M>=540)&(g.M<open_minutes[dd]-60)&np.isin(g.D,days)&(g.D>=0)&(g.M%5==0))
    hold=int(np.median(open_minutes-540))
    for policy in ['research_original','exit_before_ice','working_window']:
        config=dict(off=1.0,wait=60,hold=max(hold,70),tp=1.,mode='fade',depth=2)
        if policy=='working_window':
            config['hold']=600
        if policy=='research_original':
            trades=R.simulate(g,config,slots)
        else:
            with patch.object(R,'_simulate',bounded_simulate):
                trades=R.simulate(g,config,slots)
        for selection in ['all_cycles','one_pair']:
            t=trades if selection=='all_cycles' else R.one_contract(trades,slots,60)
            if not len(t):
                continue
            late=int((g.M[t.exit_i.to_numpy()]>open_minutes[t.day.to_numpy()]-1).sum())
            daily=t.groupby('day').net.sum()
            rows.append({'period':period,'exit_policy':policy,'selection':selection,'trades':len(t),
                         'days_with_trades':t.day.nunique(),'mean_pct':t.net.mean(),'sum_pct':t.net.sum(),
                         'win_pct':float(t.net.gt(0).mean()*100),'after_ice_exits':late,
                         't_active_days':daily.mean()/(daily.std(ddof=1)/np.sqrt(len(daily))) if len(daily)>1 else np.nan})
            output=t.copy();output['date']=g.days[output.day].astype(str)
            output.to_csv(OUT/f'orange_history_{period}_{policy}_{selection}.csv',index=False)
        print(period,policy,'complete',flush=True)
pd.DataFrame(rows).to_csv(OUT/'orange_history_comparison.csv',index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False),flush=True)

stress=[]
quarters=[]
base_daily=None
for depth in [2,3,5,10]:
    days=np.arange(len(g.days))
    dd=np.clip(g.D,0,None)
    slots=np.flatnonzero((g.M>=540)&(g.M<open_minutes[dd]-60)&np.isin(g.D,days)&(g.D>=0)&(g.M%5==0))
    cfg=dict(off=1.,wait=60,hold=600,tp=1.,mode='fade',depth=depth)
    with patch.object(R,'_simulate',bounded_simulate):
        all_trades=R.simulate(g,cfg,slots)
    selected=R.one_contract(all_trades,slots,60).copy()
    selected['date']=g.days[selected.day]
    for period,sub in [('all',selected),('weekdays',selected[selected.date.dt.weekday<5]),
                       ('weekends',selected[selected.date.dt.weekday>=5])]:
        stress.append(dict(depth_ticks=depth,period=period,n=len(sub),mean_pct=sub.net.mean(),
                           net_sum_pct=sub.net.sum(),worst_pct=sub.net.min(),
                           mean_if_cost_plus_0_084=sub.net.mean()-.084))
    if depth==2:
        base_daily=selected.groupby('date').net.sum().reindex(g.days,fill_value=0)
        for quarter,sub in selected.groupby(selected.date.dt.to_period('Q')):
            quarters.append(dict(quarter=str(quarter),n=len(sub),mean_pct=sub.net.mean(),sum_pct=sub.net.sum()))
pd.DataFrame(stress).to_csv(OUT/'orange_depth_stress.csv',index=False)
pd.DataFrame(quarters).to_csv(OUT/'orange_quarters.csv',index=False)
print('DEPTH STRESS\n',pd.DataFrame(stress).round(4).to_string(index=False),flush=True)
print('QUARTERS\n',pd.DataFrame(quarters).round(4).to_string(index=False),flush=True)
daily=pd.read_csv(ROOT/'data/backtest_all/daily.csv',index_col=0,parse_dates=True)
common=daily.index.intersection(base_daily.index)
corr=[]
for col in daily.columns:
    if col.startswith('РАССВЕТ'):
        corr.append({'strategy':col,'common_days':len(common),'correlation':base_daily.loc[common].corr(daily.loc[common,col].fillna(0))})
pd.DataFrame(corr).to_csv(OUT/'orange_dawn_correlations.csv',index=False)
print('CORRELATIONS\n',pd.DataFrame(corr).round(3).to_string(index=False),flush=True)
