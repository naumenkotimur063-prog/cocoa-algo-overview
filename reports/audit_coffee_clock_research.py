from pathlib import Path
from unittest.mock import patch
import sys,pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'reports'))
import src.session_clock as clock
import research_ambush_improve as R
from extend_asset_selection import orb_day
O=ROOT/'reports/strategy_ideas_review_2026-11-05';O.mkdir(exist_ok=True)
g=R.Grid('COFFEE');nm=g.nm;n=len(g.days);a={k:getattr(g,k)[:n*nm].reshape(n,nm) for k in ['O','H','L','C','traded']};rows=[];audit=[]
for policy,hours in [('project_0445',(285,810)),('official_regular_0415',(255,810))]:
 with patch.dict(clock.HOURS,{'COFFEE':hours}):
  windows=[]
  for d in g.days:
   try:windows.append(clock.leader_window('COFFEE',d.date()))
   except clock.CalendarUnavailable:windows.append((0,0))
  for d,(op,cl) in zip(g.days,windows):audit.append(dict(policy=policy,date=str(d.date()),open_msk=op,close_msk=cl,available=bool(op)))
  for width in [5,15,30,60]:
   for stop in [False,True]:
    vals=[];dates=[]
    for i,d in enumerate(g.days):
     op,cl=windows[i]
     if d.weekday()>=5 or op<=0:continue
     rr=orb_day(*(a[k][i] for k in ['O','H','L','C','traded']),g.spec,op,1424,width,stop)
     if rr:vals.append(rr[0]['net']);dates.append(d)
    t=pd.Series(vals,index=pd.to_datetime(dates));cal=pd.date_range(g.days.min(),g.days.max());daily=t.reindex(cal,fill_value=0);eq=np.r_[0,daily.cumsum()]
    rows.append(dict(policy=policy,width_minutes=width,stop=stop,trades=len(t),mean_pct=t.mean(),annual_pct=t.sum()*365/len(cal),sharpe=daily.mean()/daily.std()*np.sqrt(365),sum_pct=t.sum(),dd_pct=(eq-np.maximum.accumulate(eq)).min()))
pd.DataFrame(rows).to_csv(O/'coffee_clock_sensitivity.csv',index=False);pd.DataFrame(audit).to_csv(O/'coffee_clock_days.csv',index=False)
assert clock.HOURS['COFFEE']==(285,810)
print(pd.DataFrame(rows).to_string(index=False))
