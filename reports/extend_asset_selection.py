"""Additional replay of existing price-only rules, with gap-aware ORB executions."""
from pathlib import Path
import ast,sys,types
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'reports'))
import research_ambush_improve as R, research_new_ideas as N, research_more as M
from src.specs import SPECS
from src.session_clock import leader_window,CalendarUnavailable
O=ROOT/'reports/asset_selection_2026-11-05'
def orb_day(Oo,H,L,C,traded,sp,start,end,width=30,stop=False,extra=0.):
 start-=420;end-=420;last=start+width
 if not 0<=start<last<end<len(C):return []
 hi=np.nanmax(H[start:last]);lo=np.nanmin(L[start:last])
 if not np.isfinite(hi+lo) or hi<=lo:return []
 up=hi+sp.tick;dn=lo-sp.tick
 u=np.flatnonzero(traded[last:end] & (H[last:end]>=up));v=np.flatnonzero(traded[last:end] & (L[last:end]<=dn))
 fu=last+u[0] if len(u) else 10**9;fd=last+v[0] if len(v) else 10**9
 if fu==fd:return []
 f=min(fu,fd)
 if f>=end or not np.isfinite(Oo[f]):return []
 side=1 if fu<fd else -1
 entry=(max(up,Oo[f])+sp.tick) if side>0 else (min(dn,Oo[f])-sp.tick)
 if not entry>0:return []
 exit_=Oo[end];e=end
 if stop:
  sl=dn if side>0 else up
  hit=np.flatnonzero(traded[f:end+1] & ((L[f:end+1]<=sl) if side>0 else (H[f:end+1]>=sl)))
  if len(hit):
   e=f+hit[0];exit_=(min(sl,Oo[e])-sp.tick) if side>0 else (max(sl,Oo[e])+sp.tick)
 if not np.isfinite(exit_):return []
 return [dict(net=side*(exit_/entry-1)*100-sp.cost_pct(entry)-extra,side=side,entry=entry,exit=exit_,fill=f,exit_i=e)]

def run():
 rows=[]
 for asset in ['ORANGE','COCOA','COFFEE']:
  g=R.Grid(asset);nm=g.nm;n=len(g.days);sp=g.spec;cal=pd.date_range(g.days.min(),g.days.max());arrays={k:getattr(g,k)[:n*nm].reshape(n,nm) for k in ['O','H','L','C','traded']}
  wins=[]
  for day in g.days:
   try:wins.append(leader_window(asset,day.date()))
   except CalendarUnavailable:wins.append((0,0))
  wins=np.array(wins);g.ice_close=np.where(wins[:,1]>0,wins[:,1],g.ice_close)
  for width in [5,15,30,60]:
   for st in [False,True]:
    tr=[]
    for i,d in enumerate(g.days):
     if d.weekday()>=5 or wins[i,0]<=0:continue
     rr=orb_day(*(arrays[k][i] for k in ['O','H','L','C','traded']),sp,int(wins[i,0]),1424,width,st)
     tr.extend(dict(day=i,date=str(d.date()),**r) for r in rr)
    t=pd.DataFrame(tr);key=f'orb_strict_{width}_{st}';t.to_csv(O/'trades'/f'{asset}_{key}.csv',index=False)
    for period,lo,hi in [('all',cal.min(),cal.max()),('before_2026',cal.min(),pd.Timestamp('2025-12-31')),('2026',pd.Timestamp('2026-01-01'),cal.max())]:
     q=t[pd.to_datetime(t.date).between(lo,hi)] if len(t) else t;ds=q.groupby('date').net.sum() if len(q) else pd.Series(dtype=float);ds.index=pd.to_datetime(ds.index);ds=ds.reindex(pd.date_range(lo,hi),fill_value=0);eq=np.r_[0,ds.cumsum()]
     rows.append(dict(asset=asset,key=key,name=f'ORB ICE {width} мин, stop={st}',period=period,trades=len(q),mean_pct=q.net.mean() if len(q) else np.nan,annual_pct=q.net.sum()*365/len(ds),sum_pct=q.net.sum(),sharpe=ds.mean()/ds.std()*np.sqrt(365) if ds.std()>0 else np.nan,dd_pct=(eq-np.maximum.accumulate(eq)).min(),worst_pct=q.net.min() if len(q) else np.nan,best_pct=q.net.max() if len(q) else np.nan))
  print('STRICT ORB',asset,'done',flush=True)
  if asset!='ORANGE':continue
  # Extract only pure analysis functions from the existing backtest, not the live entrypoint.
  src=(ROOT/'scripts/backtest_all.py').read_text(encoding='utf8');tree=ast.parse(src)
  funcs=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ['ambush_slots','side_rule','ambush_run']]
  def scale_ratio(z):
   if z is None:return 1
   return next((r for b,r in [(1.,6),(.75,5),(.5,4),(.25,3),(0.,2)] if abs(z)>b),1)
  al=types.SimpleNamespace(OFFSET_PCT=.4,Z_THRESHOLD=.75,Z_RATIO=4,MOVE_MIN_PCT=.5,scale_ratio=scale_ratio,round_away=lambda price,side,tick: float(np.floor(price/tick)*tick if side>0 else np.ceil(price/tick)*tick))
  ns=dict(np=np,pd=pd,SPECS={'COCOA':sp},al=al,OPEN_FIRST=705,OPEN_LAST=1105,STEP=5,WAIT=60,HOLD=60,DEPTH=2)
  exec(compile(ast.Module(body=funcs,type_ignores=[]),'<pure ambush functions>','exec'),ns)
  b=pd.read_parquet(ROOT/'data/cache/ORANGE_m1_front_ext.parquet');b['date']=b.begin.dt.normalize();s=ns['ambush_slots'](b)
  C=arrays['C'];first=np.array([pd.Series(c).dropna().iloc[0] for c in C])
  def last(cut):return np.array([pd.Series(c[:cut-420]).dropna().iloc[-1] if pd.Series(c[:cut-420]).notna().any() else np.nan for c in C])
  def z(cut):
   v=pd.Series((last(cut)/first-1)*100);p=v.dropna().shift();return ((v-p.rolling(60,20).mean())/p.rolling(60,20).std()).to_numpy()
  tab=pd.DataFrame({'z_m660':z(660),'z_m705':z(705)},index=[x.date() for x in g.days])
  for key in ['ЗАСАДА','НА РАССВЕТЕ','ПО ШКАЛЕ','ПО ШКАЛЕ 11:45','С ФИЛЬТРОМ']:
   t=ns['ambush_run'](key,s,tab,True);t['date']=t.d.astype(str) if len(t) else pd.Series(dtype=str)
   fname='ambush_'+str(['ЗАСАДА','НА РАССВЕТЕ','ПО ШКАЛЕ','ПО ШКАЛЕ 11:45','С ФИЛЬТРОМ'].index(key));t.to_csv(O/'trades'/f'ORANGE_{fname}.csv',index=False)
   for period,lo,hi in [('all',cal.min(),cal.max()),('before_2026',cal.min(),pd.Timestamp('2025-12-31')),('2026',pd.Timestamp('2026-01-01'),cal.max())]:
    q=t[pd.to_datetime(t.date).between(lo,hi)] if len(t) else t;ds=q.groupby('date').net.sum() if len(q) else pd.Series(dtype=float);ds.index=pd.to_datetime(ds.index);ds=ds.reindex(pd.date_range(lo,hi),fill_value=0);eq=np.r_[0,ds.cumsum()]
    rows.append(dict(asset=asset,key=fname,name=key,period=period,trades=len(q),mean_pct=q.net.mean() if len(q) else np.nan,annual_pct=q.net.sum()*365/len(ds),sum_pct=q.net.sum(),sharpe=ds.mean()/ds.std()*np.sqrt(365) if ds.std()>0 else np.nan,dd_pct=(eq-np.maximum.accumulate(eq)).min(),worst_pct=q.net.min() if len(q) else np.nan,best_pct=q.net.max() if len(q) else np.nan))
 pd.DataFrame(rows).to_csv(O/'strict_comparisons.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':run()
