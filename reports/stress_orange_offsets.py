from pathlib import Path
import sys,inspect,numpy as np,pandas as pd
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import research_ambush_improve as R
from src.session_clock import leader_window
O=ROOT/'reports/asset_selection_2026-11-05';g=R.Grid('ORANGE');w=np.array([leader_window('ORANGE',d.date()) for d in g.days]);dd=np.clip(g.D,0,None)
s=inspect.getsource(R._simulate).replace('same_day = swv(g.D, wait)[i] == g.D[i][:, None]','same_day = (swv(g.D, wait)[i] == g.D[i][:, None]) & swv(g.traded, wait)[i]\n    same_day &= swv(g.M, wait)[i] < g.forced_exit[g.D[i]][:, None]').replace('day_end = g.D[f] * g.nm + (LAST_EXIT - DAY0)','day_end = g.D[f] * g.nm + (g.forced_exit[g.D[f]] - DAY0)').replace('hit[:, 0] = False','hit &= swv(g.traded, hold + 1)[f]\n        hit[:, 0] = False')
ns=dict(R.__dict__);exec(s,ns);rows=[]
for family in ['quiet','sunset']:
 lo=np.full(len(g.days),540) if family=='quiet' else w[:,1];hi=w[:,0]-60 if family=='quiet' else np.full(len(g.days),1410);g.forced_exit=w[:,0]-1 if family=='quiet' else np.full(len(g.days),1424)
 slots=np.flatnonzero((g.D>=0)&(g.M>=lo[dd])&(g.M<hi[dd])&(g.M%5==0));slots=slots[np.isfinite(g.C[slots-1])]
 for off in [.8,1.,1.5]:
  for depth in [2,5,10]:
   with patch.object(R,'_simulate',ns['_simulate']):t=R.simulate(g,dict(off=off,wait=60,hold=600,tp=1.,mode='fade',depth=depth),slots)
   t=R.one_contract(t,slots,60)
   for period,sel in [('all',np.ones(len(t),bool)),('before_2026',g.days[t.day.to_numpy()]<R.SPLIT),('2026',g.days[t.day.to_numpy()]>=R.SPLIT)]:
    v=t[sel].net;rows.append(dict(family=family,off=off,depth=depth,period=period,trades=len(v),mean_pct=v.mean(),mean_extra_010=v.mean()-.10,sum_pct=v.sum()))
pd.DataFrame(rows).to_csv(O/'orange_offset_depth.csv',index=False)
print(pd.DataFrame(rows).query("period=='all' and off==1.5").to_string(index=False))
