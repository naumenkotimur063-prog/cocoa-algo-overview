"""Offline robustness suite. Writes reports only; never imports live order code."""
from pathlib import Path
import sys,json,hashlib,time,argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from src.specs import SPECS
from src.session_clock import leader_window,CalendarUnavailable
import research_ambush_improve as R
OUT=ROOT/'reports/bootstrap_2026-11-05';OUT.mkdir(exist_ok=True)
SEED=20261105;B=5000;P=60;H=365;WARM=70
rng=np.random.default_rng(SEED)
POS=pd.read_csv(ROOT/'reports/positive_strategies_2026-11-05/positive_strategies.csv')
ASSETS={'Какао':'COCOA','Кофе':'COFFEE','Апельсиновый сок':'ORANGE'}
MODELS=[(r.iloc[0],ASSETS[r.iloc[1]]) for _,r in POS[POS.iloc[:,2]=='Бэктест'].iterrows()]

def indices(rng,n,h,b,block,weights=None):
 out=np.empty((b,h),dtype=np.int32)
 out[:,0]=rng.choice(n,b,p=weights)
 for j in range(1,h):
  restart=rng.random(b)<1/block
  out[:,j]=np.where(restart,rng.choice(n,b,p=weights),(out[:,j-1]+1)%n)
 return out

def metric(paths,counts=None):
 totals=paths.sum(1);eq=np.cumsum(paths,axis=1);peak=np.maximum.accumulate(np.c_[np.zeros(len(eq)),eq],axis=1)[:,1:]
 dd=(eq-peak).min(1);sd=paths.std(1,ddof=1);sh=np.divide(paths.mean(1),sd,out=np.full(len(eq),np.nan),where=sd>0)*np.sqrt(365)
 out={'p_loss':float((totals<0).mean()),'total_p05':float(np.quantile(totals,.05)),'total_p50':float(np.median(totals)),'total_p95':float(np.quantile(totals,.95)),'dd_p05':float(np.quantile(dd,.05)),'dd_p50':float(np.median(dd)),'sharpe_p50':float(np.nanmedian(sh)) if np.isfinite(sh).any() else np.nan}
 if counts is not None:
  nn=counts.sum(1);valid=nn>0;av=np.divide(totals,nn,out=np.full(len(nn),np.nan),where=valid)
  out.update(n_trades_p50=float(np.median(nn)),mean_trade_p05=float(np.nanquantile(av,.05)),mean_trade_p50=float(np.nanmedian(av)),mean_trade_p95=float(np.nanquantile(av,.95)),p_no_trades=float((~valid).mean()))
 return out

def load_pnl():
 hist=pd.read_csv(ROOT/'data/backtest_all/daily.csv',index_col=0);bs=pd.read_csv(ROOT/'data/backtest_all/summary.csv');ps=pd.read_csv(ROOT/'reports/final_analysis_2026-11-05/passive_backtest.csv');result=[]
 for name,asset in MODELS:
  if name.startswith('РАССВЕТ'):
   col=name+' / '+('какао' if asset=='COCOA' else 'кофе');v=hist[col].dropna();dates=pd.to_datetime(v.index)
   day=pd.DataFrame({'ret':v.values,'n':(v.values!=0).astype(int)},index=dates)
  else:
   ts=pd.concat([pd.read_csv(ROOT/f'reports/final_analysis_2026-11-05/passive_{name}_{asset}_{period}.csv') for period in ['before_2026','2026']],ignore_index=True)
   x=ps[(ps.family==name)&(ps.asset==asset)&(ps.selection=='one_pair')]
   day=ts.groupby('date').agg(ret=('net','sum'),n=('net','size'));day.index=pd.to_datetime(day.index)
   day=day.reindex(pd.date_range(x.from_date.min(),x.to_date.max()),fill_value=0)
  day=day.reindex(pd.date_range(day.index.min(),day.index.max()),fill_value=0)
  result.append((name,asset,'history',day))
 n=pd.read_csv(ROOT/'reports/final_analysis_2026-11-05/normalized_cycles.csv')
 n=n[n.valid & n.closed_trade & n.sequential & n['mode'].eq('shadow') & n.day.between('2026-09-21','2026-11-04')]
 for (name,asset),g in n.groupby(['strategy','asset']):
  if g.pct.mean()<=0:continue
  day=g.groupby('day').agg(ret=('pct','sum'),n=('pct','size'));day.index=pd.to_datetime(day.index)
  result.append((name,asset,'observed_forward',day.reindex(pd.date_range('2026-09-21','2026-11-04'),fill_value=0)))
 return result

def pnl_bootstrap():
 rows=[];nulls=[]
 for name,asset,source,d in load_pnl():
  x=d.ret.to_numpy();nn=d.n.to_numpy();n=len(x)
  for mode,L in [('iid_days',1),('stationary_5',5),('stationary_20',20),('last_half_5',5),('extra_cost_0.10pp',5),('extra_cost_0.25pp',5)]:
   y=x.copy();num=nn.copy()
   if mode=='last_half_5':y=y[len(y)//2:];num=num[len(num)//2:]
   if mode.startswith('extra_cost'):y=y-float(mode.split('_')[-1].replace('pp',''))*num
   ids=indices(rng,len(y),H,B,L)
   rows.append(dict(strategy=name,asset=asset,source=source,scenario=mode,bootstrap_paths=B,horizon_calendar_days=H,**metric(y[ids],num[ids])))
  for L in [5,20]:
   ids=indices(rng,n,n,B,L)
   obs=x.mean();centered=x-x.mean();draw=centered[ids].mean(1)
   p=(1+(draw>=obs).sum())/(B+1)
   nulls.append(dict(strategy=name,asset=asset,source=source,block=L,p_raw=p,sample_days=n,sample_trades=nn.sum()))
  print('PNL',source,asset,name,flush=True)
 null=pd.DataFrame(nulls)
 for _,ix in null.groupby(['source','block']).groups.items():
  order=null.loc[ix].sort_values('p_raw').index;m=len(order);adj=np.maximum.accumulate(null.loc[order,'p_raw'].to_numpy()*np.arange(m,0,-1));null.loc[order,'p_holm_selected_family']=np.minimum(adj,1)
 pd.DataFrame(rows).to_csv(OUT/'pnl_bootstrap.csv',index=False);null.to_csv(OUT/'null_tests.csv',index=False)

def passive(O,Hh,L,C,traded,sp,lo,hi,end,depth=2,cost_extra=0):
 """Sequential two-sided limits, conservative ambiguous OHLC handling."""
 returns=[];size=len(C);slot=int(lo)
 while slot<hi and slot<end:
  k=slot-420
  if k<1 or not np.isfinite(C[k-1]):slot+=5;continue
  ref=C[k-1];up=np.ceil(ref*1.01/sp.tick-1e-9)*sp.tick;dn=np.floor(ref*.99/sp.tick+1e-9)*sp.tick
  stop=min(k+60,end-420,size);valid=traded[k:stop]
  u=np.flatnonzero(valid & (Hh[k:stop]>=up+depth*sp.tick));v=np.flatnonzero(valid & (L[k:stop]<=dn-depth*sp.tick))
  fu=u[0]+k if len(u) else 10**9;fd=v[0]+k if len(v) else 10**9
  if fu==fd or min(fu,fd)==10**9:
   slot+=60;continue
  fill=min(fu,fd);side=-1 if fu<fd else 1;entry=up if side<0 else dn
  target=np.ceil(ref/sp.tick)*sp.tick if side>0 else np.floor(ref/sp.tick)*sp.tick
  e=end-420
  if e>=size or not np.isfinite(O[e]):break
  valid=traded[fill+1:e+1]
  hits=np.flatnonzero(valid & ((Hh[fill+1:e+1]>=target+depth*sp.tick) if side>0 else (L[fill+1:e+1]<=target-depth*sp.tick)))
  exit_i=fill+1+hits[0] if len(hits) else e;px=target if len(hits) else O[e]
  returns.append(side*(px/entry-1)*100-sp.cost_pct(entry,True,bool(len(hits)))-cost_extra)
  slot=int(np.ceil((exit_i+421)/5)*5)
 return returns

def prepare(asset):
 g=R.Grid(asset);N=len(g.days);nm=g.nm
 arrays={k:getattr(g,k)[:N*nm].reshape(N,nm) for k in ['O','H','L','C','traded']}
 cal=pd.date_range(g.days.min(),g.days.max());lookup={d:i for i,d in enumerate(g.days)};donor=np.array([lookup.get(d,-1) for d in cal]);windows=[]
 for d in g.days:
  try:windows.append(leader_window(asset,d.date()))
  except CalendarUnavailable:windows.append((0,0))
 # Joint local/fair basis increments, with the same freshness as the preserved convergence study.
 basis=np.full((N,nm),np.nan);prevbase=np.full(N,np.nan)
 if asset=='COCOA':
  import research_dawn_converge as cv
  bars,ice,si=cv.load();m=cv.basis_series(bars,ice,si);mins=m.begin.dt.hour*60+m.begin.dt.minute
  di=g.days.get_indexer(m.begin.dt.normalize());ok=(di>=0)&mins.between(420,1429)&m.basis.notna()
  basis[di[ok],mins[ok]-420]=m.loc[ok,'basis']
  prev=np.nan
  for i in range(N):
   prevbase[i]=prev;v=basis[i,:max(0,g.ice_close[i]-420)];v=v[np.isfinite(v)]
   if len(v):prev=v[-1]
 rv=np.nanstd(np.diff(np.log(arrays['C']),axis=1),axis=1)
 return g,arrays,cal,donor,np.array(windows),basis,prevbase,rv

SCENARIOS={'block5':dict(block=5,vol=1.),'block20':dict(block=20,vol=1.),'low_vol':dict(block=5,vol=.6),'high_vol':dict(block=5,vol=1.8),'trend_up':dict(block=10,vol=1.,trend=.0015),'trend_down':dict(block=10,vol=1.,trend=-.0015),'jump_stress':dict(block=10,vol=1.4,jump=True),'execution_stress':dict(block=5,vol=1.,depth=5,extra=.10),'no_edge_signs':dict(block=5,vol=1.,noedge=True),'switching_vol':dict(block=5,vol=1.,switching=True)}

def synth_indices(cal,rng,length,L):
 # Whole calendar days; matching weekday on restarts preserves weekend participation.
 out=np.empty(length,dtype=int);cur=-1;start=int(cal[0].weekday())
 for j in range(length):
  wd=(start+j)%7
  if cur<0 or cur+1>=len(cal) or rng.random()<1/L:
   pool=np.flatnonzero(cal.weekday==wd);cur=int(rng.choice(pool))
  else:cur+=1
  out[j]=cur
 return out

def price_bootstrap():
 rows=[];examples=[];sourceinfo=[]
 for asset in ['COCOA','COFFEE','ORANGE']:
  g,a,cal,donor,windows,basis,prevbasis,rv=prepare(asset);sp=SPECS[asset];nm=g.nm
  names=[n for n,aa in MODELS if aa==asset];anchor=float(np.nanmedian(a['C'][:,0]));anchor=anchor if np.isfinite(anchor) else float(np.nanmedian(a['C']))
  sourceinfo.append(dict(asset=asset,from_date=str(cal.min().date()),to_date=str(cal.max().date()),calendar_days=len(cal),observed_days=len(g.days),basis_days=int(np.isfinite(prevbasis).sum()),anchor=anchor))
  # Donor overnight returns. Contract switches cannot be reliably removed from the front-only cache.
  gaps=np.zeros(len(g.days));previous=np.nan
  for i in range(len(g.days)):
   v=a['C'][i];vv=v[np.isfinite(v)]
   if len(vv):
    gaps[i]=np.log(vv[0]/previous) if np.isfinite(previous) else 0.;previous=vv[-1]
  for scenario,cfg in SCENARIOS.items():
   allpaths={name:[] for name in names};allcounts={name:[] for name in names};extremes={name:[] for name in names};validbasis=0
   for path in range(P):
    # Common random numbers across scenarios: parameter changes have matched donor blocks when L matches.
    prng=np.random.default_rng(SEED+100000*['COCOA','COFFEE','ORANGE'].index(asset)+path)
    chosen=synth_indices(cal,prng,H+WARM,cfg['block']);volstate=0;level=anchor;previous_ice=np.nan;previous_basis=np.nan
    hist={k:[] for k in ['morning','early','evening']};rets={name:np.zeros(H) for name in names};counts={name:np.zeros(H,dtype=int) for name in names};trades={name:[] for name in names}
    for j,ci in enumerate(chosen):
     ii=donor[ci]
     if ii<0:continue
     C0=a['C'][ii];v=np.flatnonzero(np.isfinite(C0))
     if not len(v):continue
     first=v[0];base=C0[first];scale=cfg['vol'];trend=cfg.get('trend',0.)
     if cfg.get('switching'):
      if prng.random()<.05:volstate=1-volstate
      scale=.6 if volstate==0 else 1.8
     progress=np.maximum(np.arange(nm)-first,0)/max(1,nm-first-1)
     # Rebase contiguous log-return paths; OHLC relative excursions remain ordered.
     logpath=np.log(C0/base)*scale+trend*progress
     if cfg.get('noedge'):
      rr=np.diff(np.log(C0),prepend=np.log(base));rr=np.nan_to_num(rr);logpath=np.cumsum(rr*prng.choice([-1,1],nm));logpath[~np.isfinite(C0)]=np.nan
     if cfg.get('jump') and prng.random()<.08:
      at=int(prng.integers(max(first,1),nm-1));logpath[at:]+=float(prng.choice([-1,1])*.03)
     gap=gaps[ii]*scale
     dayanchor=level*np.exp(gap);C=dayanchor*np.exp(logpath)
     # Transport each minute's OHLC offsets from close using the same log scale.
     O=C*np.exp(np.log(a['O'][ii]/C0)*scale);Hh=C*np.exp(np.log(a['H'][ii]/C0)*scale);L=C*np.exp(np.log(a['L'][ii]/C0)*scale)
     if cfg.get('noedge'):
      # OHLC envelope is transported around the randomized close, without assuming an intrabar order.
      O=np.r_[dayanchor,C[:-1]];O[~np.isfinite(C)]=np.nan;Hh=np.maximum(O,C)*np.exp(np.maximum(np.log(a['H'][ii]/C0),0));L=np.minimum(O,C)*np.exp(np.minimum(np.log(a['L'][ii]/C0),0))
     assert np.all(Hh[np.isfinite(Hh)]>=L[np.isfinite(L)])
     traded=a['traded'][ii];cm=int(g.ice_close[ii]);openm=int(windows[ii,0]);end=1424
     def last(before):
      ix=np.flatnonzero(np.isfinite(C)&(np.arange(nm)<before-420));return C[ix[-1]] if len(ix) else np.nan
     p660=last(660);p630=last(630);pice=last(cm);pclose=last(1425)
     raw={'morning':(p660/C[first]-1)*100,'early':(p630/C[first]-1)*100,'evening':(p660/previous_ice-1)*100 if np.isfinite(previous_ice) else np.nan}
     z={}
     for key,value in raw.items():
      past=np.array(hist[key][-60:]);past=past[np.isfinite(past)]
      z[key]=(value-past.mean())/past.std(ddof=1) if len(past)>=20 and past.std(ddof=1)>0 else np.nan
      if np.isfinite(value):hist[key].append(value)
     z['hybrid']=(z['morning']+z['evening'])/2
     synthetic_basis=None;oldbasis=previous_basis
     if np.isfinite(prevbasis[ii]):
      delta=(basis[ii]-prevbasis[ii])*scale
      # Common resampling of local/fair basis changes, not an independent fair-price draw.
      # Added local trend/jump is not added to fair factor: deliberately stresses convergence.
      disturbance=(logpath-np.log(C0/base)*scale)*100
      synthetic_basis=(previous_basis if np.isfinite(previous_basis) else prevbasis[ii])+delta+disturbance
      vb=synthetic_basis[:max(0,cm-420)];vb=vb[np.isfinite(vb)]
      if len(vb):previous_basis=vb[-1]
     if j>=WARM:
      day=j-WARM
      for name in names:
       rr=[]
       if name.startswith('РАССВЕТ'):
        key='hybrid' if 'ГИБРИД' in name else 'early' if 'РАНО' in name else 'evening' if 'С ВЕЧЕРА' in name else 'morning';zz=z[key];entry=p630 if key=='early' else p660
        side=-1 if zz>.75 else 1 if zz<-.75 else 0
        ex=pice if 'ДО ICE' in name or 'СХОЖДЕНИЯ' in name else pclose
        eligible=True
        if 'СХОЖДЕНИЯ' in name:
         eligible=synthetic_basis is not None and np.isfinite(oldbasis)
         if eligible:
          validbasis+=1;ok=np.isfinite(synthetic_basis)&(np.arange(nm)>=705-420)&(np.arange(nm)<cm-420)
          hits=np.flatnonzero(ok & (side*(synthetic_basis-oldbasis)>=0)) if side else []
          if len(hits):ex=C[hits[0]]
        if side and eligible and np.isfinite(entry) and np.isfinite(ex):rr=[side*(ex/entry-1)*100-sp.cost_pct(entry)-cfg.get('extra',0.)]
       elif name=='ТИШИНА' and openm>0:
        rr=passive(O,Hh,L,C,traded,sp,540,openm-60,openm-1,cfg.get('depth',2),cfg.get('extra',0.))
       elif name=='ЗАКАТ':rr=passive(O,Hh,L,C,traded,sp,cm,1410,end,cfg.get('depth',2),cfg.get('extra',0.))
       elif name=='ТИШИНА полный выходной' and cal[ci].weekday()>=5:rr=passive(O,Hh,L,C,traded,sp,540,1410,end,cfg.get('depth',2),cfg.get('extra',0.))
       rets[name][day]=sum(rr);counts[name][day]=len(rr);trades[name].extend(rr)
      if path==0 and day%5==0:
       for minute in [540,630,660,705,cm,1424]:
        k=minute-420
        if 0<=k<nm and np.isfinite(C[k]):examples.append(dict(asset=asset,scenario=scenario,path=0,synthetic_day=day,minute=minute,close=C[k],donor_date=str(g.days[ii].date())))
     finite=C[np.isfinite(C)];level=finite[-1];previous_ice=pice
    for name in names:
     allpaths[name].append(rets[name]);allcounts[name].append(counts[name]);extremes[name].extend(trades[name])
   for name in names:
    pp=np.array(allpaths[name]);cc=np.array(allcounts[name]);ext=extremes[name]
    rows.append(dict(strategy=name,asset=asset,scenario=scenario,paths=P,horizon_calendar_days=H,total_trades_across_paths=len(ext),worst_trade=min(ext) if ext else np.nan,best_trade=max(ext) if ext else np.nan,**metric(pp,cc)))
    # Complete simulated daily outcomes, enabling independent recomputation.
    np.savez_compressed(OUT/f'price_{asset}_{names.index(name)}_{scenario}.npz',returns=pp,counts=cc)
   pd.DataFrame(rows).to_csv(OUT/'price_bootstrap.csv',index=False)
   print('PRICE',asset,scenario,'complete',flush=True)
  pd.DataFrame(sourceinfo).to_csv(OUT/'source_coverage.csv',index=False)
 pd.DataFrame(examples).to_csv(OUT/'synthetic_price_examples.csv',index=False)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--part',choices=['pnl','price','all'],default='all');parser.add_argument('--paths',type=int,default=P);args=parser.parse_args();P=args.paths
 (OUT/'config.json').write_text(json.dumps(dict(seed=SEED,pnl_paths=B,price_paths=P,horizon=H,warmup=WARM,scenarios=SCENARIOS),indent=2),encoding='utf8')
 if args.part in ['pnl','all']:pnl_bootstrap()
 if args.part in ['price','all']:price_bootstrap()
 print('COMPLETE',flush=True)
