"""Fixed-rule Orange comparison and audit of previous per-asset selections. Offline only."""
from pathlib import Path
import sys,inspect,json,hashlib
from unittest.mock import patch
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import research_ambush_improve as R
import research_new_ideas as N
import research_more as M
from src.session_clock import leader_window,CalendarUnavailable
from src.specs import SPECS
O=ROOT/'reports/asset_selection_2026-11-05';O.mkdir(exist_ok=True);(O/'trades').mkdir(exist_ok=True)
rng=np.random.default_rng(202611051);allrows=[];dailyrows=[];definitions=[];store={}
g=R.Grid('ORANGE');days=np.arange(len(g.days));nm=g.nm;sp=g.spec;bounds=np.array([leader_window('ORANGE',d.date()) for d in g.days]);opens,closes=bounds.T;g.ice_close=closes
C=g.C[:len(days)*nm].reshape(len(days),nm)
def last(cut):
 return np.array([pd.Series(c[:m-420]).dropna().iloc[-1] if pd.Series(c[:m-420]).notna().any() else np.nan for c,m in zip(C,np.broadcast_to(cut,len(C)))])
first=np.array([pd.Series(c).dropna().iloc[0] if np.isfinite(c).any() else np.nan for c in C]);pice=last(closes);pc=last(1425)
bars=pd.read_parquet(ROOT/'data/cache/ORANGE_m1_front_ext.parquet');bars['day']=bars.begin.dt.normalize();secs=bars.groupby('day').secid.last().reindex(g.days);same=secs.eq(secs.shift()).to_numpy()
def zscore(x):
 s=pd.Series(x);ss=s.dropna();p=ss.shift(1);return ((ss-p.rolling(60,20).mean())/p.rolling(60,20).std()).reindex(s.index).to_numpy()
features={};prices={}
for cut in [630,660,705]:
 prices[cut]=last(cut);features[f'm{cut}']=zscore((prices[cut]/first-1)*100)
ev=(prices[660]/np.r_[np.nan,pice[:-1]]-1)*100;ev[~same]=np.nan
features['eve']=zscore(ev);features['hybrid']=(features['m660']+features['eve'])/2

def summarize(t,ix):
 u=t[t.day.isin(ix)];calendar=pd.date_range(g.days[ix[0]],g.days[ix[-1]])
 d=u.groupby('date').net.sum() if len(u) else pd.Series(dtype=float);d.index=pd.to_datetime(d.index);d=d.reindex(calendar,fill_value=0);eq=np.r_[0,d.cumsum()];dd=(eq-np.maximum.accumulate(eq)).min();n=len(u)
 return {'trades':n,'mean_pct':u.net.mean() if n else np.nan,'sum_pct':u.net.sum(),'annual_pct':u.net.sum()*365/len(calendar),'sharpe':d.mean()/d.std(ddof=1)*np.sqrt(365) if d.std(ddof=1)>0 else np.nan,'dd_pct':dd,'worst_pct':u.net.min() if n else np.nan,'best_pct':u.net.max() if n else np.nan,'win_pct':u.net.gt(0).mean()*100 if n else np.nan,'without_best_sum_pct':u.net.sum()-u.net.max() if n else np.nan}
def add(key,name,family,t,origin,description,depth=2,primary=True):
 if 'net' not in t:t=pd.DataFrame(columns=['day','net'])
 t=t[np.isfinite(t.net)].copy();t['date']=g.days[t.day.astype(int)].astype(str) if len(t) else pd.Series(dtype=str)
 t['key']=key;t.to_csv(O/'trades'/f'{key}.csv',index=False);store[key]=t
 for period,ix in [('all',days),('before_2026',days[g.days<R.SPLIT]),('2026',days[g.days>=R.SPLIT])]:
  allrows.append(dict(key=key,name=name,family=family,origin=origin,depth=depth,primary=primary,period=period,**summarize(t,ix)))
 if depth==2:
  d=t.groupby('date').net.sum();d.index=pd.to_datetime(d.index);d=d.reindex(pd.date_range(g.days.min(),g.days.max()),fill_value=0)
  dailyrows.extend({'key':key,'date':str(k.date()),'net':v} for k,v in d.items());definitions.append(dict(key=key,name=name,family=family,origin=origin,description=description,primary=primary))

source=inspect.getsource(R._simulate)
source=source.replace('same_day = swv(g.D, wait)[i] == g.D[i][:, None]','same_day = (swv(g.D, wait)[i] == g.D[i][:, None]) & swv(g.traded, wait)[i]\n    same_day &= swv(g.M, wait)[i] < g.forced_exit[g.D[i]][:, None]')
source=source.replace('day_end = g.D[f] * g.nm + (LAST_EXIT - DAY0)','day_end = g.D[f] * g.nm + (g.forced_exit[g.D[f]] - DAY0)')
source=source.replace('hit[:, 0] = False','hit &= swv(g.traded, hold + 1)[f]\n        hit[:, 0] = False')
space=dict(R.__dict__);exec(compile(source,'<strict asset selection replay>','exec'),space);sim=space['_simulate'];dd=np.clip(g.D,0,None)
PASSIVE={
 'quiet':('Тишина до открытия ICE',np.full(len(days),540),opens-60,opens-1,600,np.ones(len(days),bool)),
 'quiet_original':('Тишина, исходное долгое удержание',np.full(len(days),540),opens-60,np.full(len(days),1424),int(np.median(opens-540)),np.ones(len(days),bool)),
 'quiet_capped_hold':('Тишина, hold с ограничением ICE',np.full(len(days),540),opens-60,opens-1,int(np.median(opens-540)),np.ones(len(days),bool)),
 'sunset':('Закат после ICE',closes,np.full(len(days),1410),np.full(len(days),1424),600,np.ones(len(days),bool)),
 'ice_open_fade':('Откат во время ICE',opens,closes-60,closes-1,600,np.ones(len(days),bool)),
 'weekend':('Тишина полный выходной',np.full(len(days),540),np.full(len(days),1410),np.full(len(days),1424),600,np.array(g.days.weekday>=5)),
 'quiet_operating':('Тишина: утро будней и полный выходной',np.full(len(days),540),np.where(g.days.weekday>=5,1410,opens-60),np.where(g.days.weekday>=5,1424,opens-1),600,np.ones(len(days),bool)),
}
for key,(name,lo,hi,end,hold,ok) in PASSIVE.items():
 for depth in [2,5,10]:
  g.forced_exit=end
  slots=np.flatnonzero((g.D>=0)&(g.M>=lo[dd])&(g.M<hi[dd])&(g.M%5==0)&ok[dd]);slots=slots[np.isfinite(g.C[slots-1])]
  with patch.object(R,'_simulate',sim):t=R.simulate(g,dict(off=1.,wait=60,hold=hold,tp=1.,mode='fade',depth=depth),slots)
  t=R.one_contract(t,slots,60)
  add(key if depth==2 else key+f'_depth{depth}',name,'passive',t,'existing_orange_research' if key!='sunset' else 'existing_family_new_orange_replay',f'off=1%, wait=60, hold={hold}; clock=Orange 08:00-14:00 NY',depth)
 # Existing research modifiers (not independent algorithms).
 if key in ['quiet','sunset']:
  for off in [.8,1.5]:
   with patch.object(R,'_simulate',sim):t=R.simulate(g,dict(off=off,wait=60,hold=hold,tp=1.,mode='fade',depth=2),slots)
   add(key+f'_off{off}',name+f' отступ {off}%','passive_modifier',R.one_contract(t,slots,60),'existing_parameter_family',f'off={off}, wait60, depth2',primary=False)
  for side in ['long','short']:
   cfg=dict(off=1.,wait=60,hold=hold,tp=1.,mode='fade',depth=2,dev_arr=np.full(len(g.C),-1 if side=='long' else 1),dev_thr=.3)
   with patch.object(R,'_simulate',sim):t=R.simulate(g,cfg,slots)
   add(key+'_'+side,name+' '+side,'passive_modifier',R.one_contract(t,slots,60),'existing_asymmetry_family','one side only',primary=False)
 print('PASSIVE',key,'done',flush=True)

# Fixed Dawn family transfers; no price/threshold tuning to Orange.
D=[('dawn_main','Рассвет основной','m660',660,'close'),('dawn_early','Рассвет рано','m630',630,'close'),('dawn_ice','Рассвет до ICE','m660',660,'ice'),('dawn_early_ice','Рассвет рано до ICE','m630',630,'ice'),('dawn_evening','Рассвет с вечера','eve',660,'close'),('dawn_hybrid','Рассвет гибрид','hybrid',660,'close'),('dawn_late','Рассвет новый сигнал 11:45','m705',705,'close'),('dawn_delayed','Рассвет сигнал 11:00, вход 11:45','m660',705,'close'),('dawn_14','Рассвет выход 14:00','m660',660,'14')]
for key,name,zkey,cut,ex in D:
 z=features[zkey];side=np.where(z>.75,-1,np.where(z<-.75,1,0));entry=prices[cut];exit_=pc if ex=='close' else pice if ex=='ice' else last(840);cost=np.array([sp.cost_pct(v) if np.isfinite(v) and v>0 else np.nan for v in entry]);r=side*(exit_/entry-1)*100-cost
 t=pd.DataFrame({'day':days,'side':side,'entry':entry,'exit':exit_,'z':z,'net':r});t=t[t.side.ne(0)]
 add(key,name,'dawn',t,'existing_family_transferred_to_orange',f'z={zkey}, cut={cut}, exit={ex}, threshold=.75, causal60/20; evening excludes roll dates')
print('DAWN done',flush=True)
# Fixed published project grids, without external data or re-optimization.
for om in [None,'ice']:
 for width in [5,15,30,60]:
  for ex in ['ice_open','close']:
   if om=='ice' and ex=='ice_open':continue
   for stop in [True,False]:
    batches=[]
    for i in days:
     if g.days[i].weekday()>=5:continue
     end=int(opens[i]-1) if ex=='ice_open' else 1424;start=None if om is None else int(opens[i])
     if start is not None and start+width>=end:continue
     t=N.orb(g,np.array([i]),start,width,end,stop)
     if len(t):batches.append(t)
    t=pd.concat(batches,ignore_index=True) if batches else pd.DataFrame()
    add(f'orb_{om}_{width}_{ex}_{stop}',f'ORB {om}, {width} мин, {ex}, stop={stop}','orb',t,'existing_grid_transferred_to_orange','original research ORB OHLC model; no intrabar order proof',primary=False)
print('ORB done',flush=True)
for firstwin in [(-30,0),(-60,0),(705,735)]:
 for lastwin in [(1394,1424),(1200,1229),(1364,1424)]:
  for thr in [0.,.3,.6]:
   t=N.intraday_momentum(g,days,firstwin,lastwin,thr)
   add(f'mom_{firstwin[0]}_{lastwin[0]}_{thr}',f'Momentum {firstwin} → {lastwin}, {thr}%','momentum',t,'existing_grid_transferred_to_orange','original momentum grid, market costs',primary=False)
for thr in [.3,.6,1.]:
 for mode in ['fade','trend']:
  t=M.morning_gap(g,days,thr,660,mode)
  add(f'gap_{thr}_{mode}',f'Гэп {mode} {thr}%','gap',t,'existing_grid_transferred_to_orange','original morning gap rule to11:00',primary=False)
for start in [1394,1364]:
 for thr in [.3,.6,1.]:
  for mode in ['fade','trend']:
   t=M.eod_reversal(g,days,start,thr,mode)
   add(f'eod_{start}_{thr}_{mode}',f'Вечерний {mode} {start} {thr}%','eod',t,'existing_grid_transferred_to_orange','original EOD rule with Orange ICE close',primary=False)
print('MARKET grids done',flush=True)
summary=pd.DataFrame(allrows);summary.to_csv(O/'orange_results.csv',index=False,encoding='utf-8-sig');pd.DataFrame(definitions).to_csv(O/'orange_definitions.csv',index=False,encoding='utf-8-sig');pd.DataFrame(dailyrows).to_csv(O/'orange_daily.csv',index=False)
# Bootstrap every fixed primary model and the two train leaders of each exploratory family.
a=summary[(summary.period=='before_2026')&(summary.depth==2)];short=set(a[a.primary].key)
for family,sub in a[~a.primary].groupby('family'):
 sub=sub[sub.trades>=20].sort_values(['sharpe','annual_pct'],ascending=False);short.update(sub.head(2).key)
boot=[]
for key in sorted(short):
 t=store[key];idx=pd.date_range(g.days.min(),g.days.max());day=t.groupby('date').net.sum();day.index=pd.to_datetime(day.index);v=day.reindex(idx,fill_value=0).to_numpy()
 count=t.groupby('date').size();count.index=pd.to_datetime(count.index);cnt=count.reindex(idx,fill_value=0).to_numpy()
 for L in [5,20]:
  n=len(v);ids=np.empty((5000,365),np.int32);ids[:,0]=rng.integers(n,size=5000)
  for j in range(1,365):ids[:,j]=np.where(rng.random(5000)<1/L,rng.integers(n,size=5000),(ids[:,j-1]+1)%n)
  for cost in [0.,.10]:
   x=v[ids]-cost*cnt[ids];total=x.sum(1);eq=np.cumsum(x,axis=1);peak=np.maximum.accumulate(np.c_[np.zeros(len(eq)),eq],axis=1)[:,1:]
   boot.append(dict(key=key,block=L,extra_cost_pct=cost,p_loss=(total<0).mean(),total_p05=np.quantile(total,.05),total_p50=np.median(total),total_p95=np.quantile(total,.95),dd_p05=np.quantile((eq-peak).min(1),.05)))
pd.DataFrame(boot).to_csv(O/'orange_bootstrap.csv',index=False)
# Every registry record has a disposition, rather than silently disappearing.
reg=pd.read_csv(ROOT/'reports/all_strategies_2026-11-04/strategy_registry.csv');reg['orange_disposition']='not an implemented independent Orange rule; inspect evidence/source'
reg.loc[reg.id.str.startswith('D'),'orange_disposition']='fixed signal/exit variants transferred and replayed; convergence unavailable without Orange ICE/FX joint data'
reg.loc[reg.id.str.startswith('Q'),'orange_disposition']='Orange passive windows/holds/asymmetry/offsets replayed; execution depths 2/5/10'
reg.loc[reg.id.isin(['N01','N02','N05','N06','N07']),'orange_disposition']='generic price-only family/grid transferred and replayed; no new forward claimed'
reg.loc[reg.id.isin(['N03','N09','N11','B01','B02','B03']),'orange_disposition']='not replayable as specified: missing independent Orange ICE basis/leader series; cocoa ICE is not substituted'
reg.loc[reg.id=='N08','orange_disposition']='two-asset cocoa-coffee rule, not a standalone Orange strategy'
reg.loc[reg.id.str.startswith('A'),'orange_disposition']='five cocoa-specific Ambush variants: negative original backtest/forward, not falsely claimed as Orange backtests'
reg.to_csv(O/'registry_coverage.csv',index=False,encoding='utf-8-sig')
print('COMPLETE',len(summary),'summary rows;',len(definitions),'base configurations;',len(boot),'bootstrap rows',flush=True)
