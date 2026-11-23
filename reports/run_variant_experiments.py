"""Reproducible paired research of all 13 registered improvement hypotheses."""
from pathlib import Path
import sys, json, hashlib, argparse, math, itertools
from dataclasses import asdict
from datetime import datetime, timezone
from statistics import NormalDist
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research_variants import RULES, BASES, SEED, replay, replay_days, Day, NM, DAY0, normalize, registry_hash, risk_quantity
from src.continuous import causal_front_bars
from src.specs import SPECS

OUT=ROOT/'reports/variant_experiments_2026-11-05'
ASSETS=['COFFEE','COCOA','ORANGE']
NORM=NormalDist()

def dump(df,name):df.to_csv(OUT/name,index=False,encoding='utf-8-sig')

def valid_bars(b,label):
    ok=(b.low>0)&(b.high>=b[['open','close','low']].max(axis=1))&(b.low<=b[['open','close']].min(axis=1))&(b.volume>=0)
    if not ok.all():dump(b.loc[~ok],f'excluded_{label}.csv')
    return b.loc[ok].copy()

def freeze():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'trades').mkdir(exist_ok=True)
    p=OUT/'protocol.json'
    protocol=dict(frozen_at=datetime.now(timezone.utc).isoformat(),seed=SEED,registry_hash=registry_hash(),rules=[asdict(r) for r in RULES],
        splits={'development':'through 2025-12-31','validation_reused':'2026-01-01..2026-06-30','evaluation_reused':'2026-07-01..archive end','recent_reconstruction':'2026-09-21..2026-11-04'},
        forward='Only signals and entries occurring after frozen_at; no retrospective relabeling as observed forward.',
        execution='Scheduled entries: first actual bar open within 5 minutes; exits within 10. Half tick per market leg plus commission. ORB: one tick trigger penetration plus one tick slippage, then half-tick. Quiet: one pair, 1.5%, 60 minute order lifetime, depth 2; target anchor; ambiguous both sides skip.',
        tests='Stationary blocks5/20, 2000 paths of365 days; paired null and Holm; price paths24x126days per10 regimes, 70warmup; costs+0.10/+0.25pp, depth2/5/10; chronological folds; removetop5; monthly/season/side; static money assumptions.',
        news='Fail closed without PIT event coverage, ±60min known events.',book='Fresh BBO <=60s, spread<=2ticks, 5level depth >=3each, |imbalance|<=0.6.',
        rvol='Before first breakout bar, cumulative volume / median previous20 same-Moscow-time sessions >=1.5, min10 observations.',
        risk='5000 rub per asset; 40% reserve; 1% per-asset cash risk; worst of3%notional and prior20+trades loss99%; integer contracts, cap1; static margin and pointvalue scenario, not historical money validation.')
    if not p.exists():p.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf8')
    else:
        old=json.loads(p.read_text(encoding='utf8'))
        if old['registry_hash']!=registry_hash():raise ValueError('Registry changed after freeze. Start a new version.')
    dump(pd.DataFrame([asdict(r) for r in RULES]),'strategy_registry.csv')

def ingest():
    frames=[];coverage=[]
    raw=ROOT/'data/research_variants/raw'
    def val(x):return float(x.get('value',0)) if isinstance(x,dict) else float(x or 0)
    for p in sorted(raw.glob('*.json')):
        j=json.loads(p.read_text(encoding='utf8'));rows=[]
        for x in j['bars']:
            t=pd.Timestamp(x['timestamp']).tz_convert('Europe/Moscow').tz_localize(None)
            if str(t.date())!=j['day']:continue
            rows.append(dict(begin=t,secid=j['symbol'],**{k:val(x[k]) for k in ['open','high','low','close','volume']}))
        if rows:frames.append(pd.DataFrame(rows))
        coverage.append(dict(symbol=j['symbol'],day=j['day'],bars=len(rows)))
    dump(pd.DataFrame(coverage),'download_coverage.csv')
    for asset,prefix in [('COFFEE','KC'),('COCOA','CC'),('ORANGE','OJ')]:
        a=[f for f in frames if f.secid.iloc[0].startswith(prefix)]
        if not a:continue
        b=pd.concat(a).drop_duplicates(['begin','secid']).sort_values(['begin','secid'])
        b.to_parquet(OUT/f'{asset}_recent_contracts.parquet',index=False)
        causal_front_bars(b).to_parquet(OUT/f'{asset}_recent_causal.parquet',index=False)
    cc=[]
    for p in (ROOT/'data/raw').glob('CC*_m1.parquet'):
        b=pd.read_parquet(p)
        if 'secid' not in b:b['secid']=p.name.split('_')[0]
        cc.append(b[['secid','begin','open','high','low','close','volume']])
    if cc:
        b=pd.concat(cc).drop_duplicates(['begin','secid'])
        causal_front_bars(b).to_parquet(OUT/'COCOA_history_causal.parquet',index=False)

def datasets():
    for asset in ASSETS:
        archived=pd.read_parquet(ROOT/f'data/cache/{asset}_m1_front_ext.parquet')
        archived=archived[['secid','begin','open','high','low','close','volume']]
        archived=valid_bars(archived,asset+'_archive')
        yield asset,'archive_front',normalize(archived)
        p=OUT/f'{asset}_recent_causal.parquet'
        if p.exists():
            recent=pd.read_parquet(p)
            if len(recent):
                # Archived warmup is used only before the raw recent causal series.
                joined=pd.concat([archived[archived.begin<recent.begin.min().normalize()],recent],ignore_index=True)
                yield asset,'recent_causal',normalize(joined)
        p=OUT/f'{asset}_history_causal.parquet'
        if p.exists():yield asset,'history_causal',normalize(valid_bars(pd.read_parquet(p),asset+'_causal'))

def daily(t,lo,hi):
    idx=pd.date_range(lo,hi);u=t[t.status.eq('closed')]
    x=u.groupby('date').net.sum();x.index=pd.to_datetime(x.index)
    c=u.groupby('date').size();c.index=pd.to_datetime(c.index)
    return x.reindex(idx,fill_value=0).to_numpy(),c.reindex(idx,fill_value=0).to_numpy()

def metrics(t,lo,hi):
    u=t[t.status.eq('closed')];v=u.net.to_numpy(float);x,n=daily(u,lo,hi);eq=np.r_[0,x.cumsum()];dd=eq-np.maximum.accumulate(eq)
    sd=x.std(ddof=1) if len(x)>1 else 0;neg=v[v<0];pos=v[v>0];nn=len(v);q=np.quantile(v,.05) if nn else np.nan
    annual=v.sum()*365/len(x) if len(x) else np.nan
    return dict(trades=nn,unresolved=int(t.status.ne('closed').sum()),stale_proxy_exits=int(t.get('exit_price_source',pd.Series(dtype=str)).eq('stale_last_proxy').sum()),mean_pct=v.mean() if nn else np.nan,median_pct=np.median(v) if nn else np.nan,sum_pct=v.sum(),annual_pct=annual,
        sharpe=x.mean()/sd*np.sqrt(365) if sd>0 else np.nan,sortino=x.mean()/np.sqrt(np.mean(np.minimum(x,0)**2))*np.sqrt(365) if (x<0).any() else np.nan,
        dd_pct=dd.min(),calmar=annual/abs(dd.min()) if dd.min()<0 else np.nan,win_pct=(v>0).mean()*100 if nn else np.nan,pf=pos.sum()/abs(neg.sum()) if len(neg) else np.nan,
        worst_pct=v.min() if nn else np.nan,best_pct=v.max() if nn else np.nan,es05_pct=v[v<=q].mean() if nn else np.nan,without_best5_pct=v.sum()-np.sort(v)[-5:].sum() if nn else np.nan,
        breakeven_extra_cost_pct=v.mean() if nn else np.nan,trades_per_year=nn*365/len(x),positive_months=int((pd.Series(x,index=pd.date_range(lo,hi)).resample('ME').sum()>0).sum()))

def blocks(rng,n,b,h,L):
    ids=np.empty((b,h),np.int32);ids[:,0]=rng.integers(n,size=b)
    for j in range(1,h):ids[:,j]=np.where(rng.random(b)<1/L,rng.integers(n,size=b),(ids[:,j-1]+1)%n)
    return ids

def holm(p):
    p=np.asarray(p);order=np.argsort(p);out=np.ones(len(p));v=0
    for k,i in enumerate(order):v=max(v,min(1.,(len(p)-k)*p[i]));out[i]=v
    return out

def evaluate():
    stats=[];audits=[];bootstrap=[];paired=[];groups=[];money=[];costs=[];folds=[];sources=[];cache={}
    for asset,source,b in datasets():
        print('replay',asset,source,len(b),flush=True)
        ts,a=replay(b,asset);a['source']=source;audits.append(a)
        if source=='recent_causal':lo=pd.Timestamp('2026-09-21');hi=min(pd.Timestamp('2026-11-04'),b.begin.max().normalize())
        else:lo=b.begin.min().normalize();hi=b.begin.max().normalize()
        if hi<lo:continue
        ts=ts[ts.date.between(str(lo.date()),str(hi.date()))].copy()
        ts['source']=source;dump(ts,f'trades/{asset}_{source}.csv');cache[(asset,source)]=(b,ts,lo,hi)
        sources.append(dict(asset=asset,source=source,from_date=str(lo.date()),to_date=str(hi.date()),bars=len(b),contracts=b.secid.nunique()))
        for rule in [r for r in RULES if r.asset==asset and not(r.book or r.news or r.quotes)]:
            t=ts[ts.key.eq(rule.key)].copy()
            periods=[('all',lo,hi)]
            if source!='recent_causal':periods += [('before_2026',lo,min(hi,pd.Timestamp('2025-12-31'))),('2026_H1',max(lo,pd.Timestamp('2026-01-01')),min(hi,pd.Timestamp('2026-06-30'))),('2026_H2',max(lo,pd.Timestamp('2026-07-01')),hi)]
            for period,a,z in periods:
                if z<a:continue
                u=t[t.date.between(str(a.date()),str(z.date()))]
                stats.append(dict(key=rule.key,name=rule.name,asset=asset,source=source,period=period,from_date=str(a.date()),to_date=str(z.date()),**metrics(u,a,z)))
            x,n=daily(t,lo,hi);rng=np.random.default_rng(SEED)
            for L in [5,20]:
                ids=blocks(rng,len(x),2000,365,L)
                for extra in [0.,.10,.25]:
                    paths=x[ids]-extra*n[ids];tot=paths.sum(1);eq=paths.cumsum(1);dd=(eq-np.maximum.accumulate(np.c_[np.zeros(len(eq)),eq],axis=1)[:,1:]).min(1)
                    bootstrap.append(dict(key=rule.key,asset=asset,source=source,block=L,extra_cost_pct=extra,paths=len(paths),p_loss=(tot<0).mean(),total_p05=np.quantile(tot,.05),total_p50=np.median(tot),total_p95=np.quantile(tot,.95),dd_p05=np.quantile(dd,.05),annual_mean_p05=np.quantile(paths.mean(1),.05)*365))
                if rule.parent:
                    base=ts[ts.key.eq(rule.parent)];y,_=daily(base,lo,hi);delta=x-y;ids=blocks(rng,len(x),2000,len(x),L)
                    means=delta[ids].mean(1);null=(delta-delta.mean())[ids].mean(1)
                    paired.append(dict(key=rule.key,parent=rule.parent,asset=asset,source=source,block=L,delta_total_pct=delta.sum(),delta_annual_pct=delta.mean()*365,delta_ci05_annual=np.quantile(means,.025)*365,delta_ci95_annual=np.quantile(means,.975)*365,p_value=(1+(null>=delta.mean()).sum())/(len(null)+1)))
            u=t[t.status.eq('closed')].copy()
            if len(u):
                u['month']=u.date.str[:7];u['side_group']=u.side.map({1:'long',-1:'short'})
                u['season']=pd.to_datetime(u.date).dt.month.map(lambda m:'winter' if m in [12,1,2] else 'spring' if m in [3,4,5] else 'summer' if m in [6,7,8] else 'autumn')
                for grouping in ['month','side_group','season']:
                    for label,v in u.groupby(grouping):groups.append(dict(key=rule.key,source=source,grouping=grouping,label=label,trades=len(v),mean_pct=v.net.mean(),sum_pct=v.net.sum(),worst_pct=v.net.min()))
            # Chronological descriptive folds: these dates have already been seen.
            for end in range(120,len(x),40):
                v=x[end:min(end+40,len(x))]
                folds.append(dict(key=rule.key,source=source,train_through=str((lo+pd.Timedelta(days=end-1)).date()),test_from=str((lo+pd.Timedelta(days=end)).date()),test_days=len(v),sum_pct=v.sum(),train_sum_pct=x[:end].sum(),note='fixed-rule descriptive fold; not fresh OOS'))
            # Integer money replay; static specifications explicitly not historical truth.
            for mode in ['one_contract','risk_cap']:
                equity=5000.;rows=[];history=[];skipped=0
                for _,v in t.sort_values(['date','entry_min']).iterrows():
                    notional=v.entry*SPECS[asset].point_value
                    stress=max(.03*notional,float(np.quantile(history[-60:],.99)) if len(history)>=20 else .03*notional)
                    q=1 if mode=='one_contract' else risk_quantity(equity,SPECS[asset].margin,stress)
                    if not np.isfinite(v.net):continue
                    pnl=v.net/100*notional;equity+=q*pnl;rows.append(q*pnl);skipped+=int(q==0);history.append(max(0,-pnl))
                eq=np.r_[5000,5000+np.cumsum(rows)];money.append(dict(key=rule.key,asset=asset,source=source,mode=mode,start_rub=5000,end_rub=equity,pnl_rub=equity-5000,dd_rub=(eq-np.maximum.accumulate(eq)).min(),traded=sum(x!=0 for x in rows),skipped=skipped,margin_assumption=SPECS[asset].margin,point_value_assumption=SPECS[asset].point_value,limitation='static FX/GO, close-to-close equity; excludes intraday margin calls'))
        for depth,extra,age,label in [(2,.10,1440,'cost_010'),(2,.25,1440,'cost_025'),(5,0,1440,'depth5'),(10,0,1440,'depth10'),(2,0,10,'last_age10'),(2,0,10,'strict_exit')]:
            if label.startswith('cost'):
                z=ts.copy();z['net']=z.net-extra
            else:
                z,_=replay(b,asset,depth=depth,fresh_age=age,strict_exit=label=='strict_exit');z=z[z.date.between(str(lo.date()),str(hi.date()))]
            for key,t in z.groupby('key'):costs.append(dict(key=key,asset=asset,source=source,stress=label,depth=depth,extra_cost_pct=extra,**metrics(t,lo,hi)))
    paired=pd.DataFrame(paired)
    if len(paired):
        paired['p_holm']=np.nan
        for _,ix in paired.groupby(['source','block']).groups.items():paired.loc[ix,'p_holm']=holm(paired.loc[ix,'p_value'])
    for name,rows in [('metrics.csv',stats),('audit.csv',pd.concat(audits,ignore_index=True)),('pnl_bootstrap.csv',bootstrap),('paired_improvements.csv',paired),('breakdowns.csv',groups),('cash_risk.csv',money),('execution_stress.csv',costs),('chronological_folds.csv',folds),('data_sources.csv',sources)]:dump(pd.DataFrame(rows),name)
    # Correlation uses synchronized calendar days, including no-trade dates.
    corr=[]
    for source in ['archive_front','recent_causal']:
        series={}
        for (asset,s),(b,t,lo,hi) in cache.items():
            if s!=source:continue
            for key,u in t[t.status.eq('closed')].groupby('key'):
                x=u.groupby('date').net.sum();x.index=pd.to_datetime(x.index);series[key]=x.reindex(pd.date_range(lo,hi),fill_value=0)
        z=pd.DataFrame(series).dropna()
        if len(z)>1:
            for k,row in z.corr().iterrows():
                for j,v in row.items():corr.append(dict(source=source,key=k,other=j,correlation=v,common_days=len(z)))
    dump(pd.DataFrame(corr),'correlations.csv')

def synthetic(paths=24,horizon=126):
    """Resample calendar-day price blocks, then RE-RUN rules and indicators.

    Volume and non-trading minutes travel with the donor. No old trade signals
    or PnLs are transported. Cross-asset paths are not joint portfolio forecasts.
    """
    scenarios={'block5':dict(block=5,vol=1.),'block20':dict(block=20,vol=1.),'quiet':dict(block=5,vol=.6),'volatile':dict(block=5,vol=1.8),'trend_up':dict(block=5,vol=1.,trend=.0015),'trend_down':dict(block=5,vol=1.,trend=-.0015),'jump':dict(block=5,vol=1.4,jump=True),'switching':dict(block=5,vol=1.,switching=True),'random_sign':dict(block=5,vol=1.,random_sign=True),'poor_execution':dict(block=5,vol=1.,depth=5,extra=.10)}
    rows=[];details=[]
    for asset in ASSETS:
        b=normalize(valid_bars(pd.read_parquet(ROOT/f'data/cache/{asset}_m1_front_ext.parquet'),asset+'_archive'))
        days={pd.Timestamp(d):Day(d,g) for d,g in b.groupby(b.begin.dt.normalize())};cal=pd.date_range(min(days),max(days));donors=list(cal)
        groups={wd:np.array([i for i,d in enumerate(cal) if d.weekday()==wd]) for wd in range(7)}
        first={d:float(g.a['open'][np.flatnonzero(g.traded)[0]]) for d,g in days.items()};last={d:float(g.a['close'][np.flatnonzero(g.traded)[-1]]) for d,g in days.items()}
        gap={};prev=None
        for d in cal:
            if d in days:
                # Do not inject raw calendar-spread changes as market overnight returns.
                same=prev in days and days[prev].secid==days[d].secid
                gap[d]=math.log(first[d]/last[prev]) if same else 0.;prev=d
        for scenario,cfg in scenarios.items():
            print('price',asset,scenario,flush=True);results={r.key:[] for r in RULES if r.asset==asset and not(r.book or r.news or r.quotes)}
            for path in range(paths):
                rng=np.random.default_rng(SEED+ASSETS.index(asset)*100000+path)
                dates=pd.date_range('2027-01-01',periods=horizon+70);parts=[];level=float(b.open.median());donor=-1;volstate=0
                for i,date in enumerate(dates):
                    if donor<0 or rng.random()<1/cfg['block'] or donor+1>=len(cal):donor=int(rng.choice(groups[date.weekday()]))
                    else:donor+=1
                    # Initial donor weekday alignment plus contiguous blocks preserves weekend masks.
                    d=cal[donor]
                    if d not in days:continue
                    src=days[d];base=first[d];scale=cfg['vol'];a=src.a
                    if cfg.get('switching'):
                        if rng.random()<.05:volstate=1-volstate
                        scale=.6 if volstate==0 else 1.8
                    logc=np.log(a['close']/base)*scale
                    if cfg.get('random_sign'):
                        ids=np.flatnonzero(np.isfinite(logc));inc=np.diff(np.r_[0,logc[ids]]);logc[ids]=np.cumsum(inc*rng.choice([-1,1],len(ids)))
                    mins=np.arange(NM)+DAY0
                    logc+=cfg.get('trend',0.)*(mins-420)/(1430-420)
                    if cfg.get('jump') and rng.random()<.08:logc[int(rng.integers(len(logc))):]+=rng.choice([-1,1])*.03
                    anchor=level*np.exp(gap[d]*scale);c=anchor*np.exp(logc)
                    z=Day.__new__(Day);z.date=date;z.secid='SYNTH';z.traded=src.traded.copy();z.first=src.first
                    o=c*np.exp(np.log(a['open']/a['close'])*scale)
                    h=np.maximum(o,c)*np.exp(np.maximum(np.log(a['high']/np.maximum(a['open'],a['close'])),0)*scale)
                    l=np.minimum(o,c)*np.exp(np.minimum(np.log(a['low']/np.minimum(a['open'],a['close'])),0)*scale)
                    z.a=dict(open=o,high=h,low=l,close=c,volume=a['volume'].copy())
                    level=float(c[np.flatnonzero(np.isfinite(c))[-1]]);parts.append(z)
                t,_=replay_days(parts,asset,depth=cfg.get('depth',2),extra=cfg.get('extra',0.))
                lo=dates[70];hi=dates[-1];t=t[t.date>=str(lo.date())]
                for key in results:
                    v=t[t.key.eq(key)];m=metrics(v,lo,hi);results[key].append(m)
                    details.append(dict(asset=asset,scenario=scenario,path=path,key=key,**m))
            for key,v in results.items():
                z=pd.DataFrame(v);rows.append(dict(key=key,asset=asset,scenario=scenario,paths=paths,horizon_days=horizon,p_loss=(z.sum_pct<0).mean(),total_p05=z.sum_pct.quantile(.05),total_p50=z.sum_pct.median(),total_p95=z.sum_pct.quantile(.95),dd_p05=z.dd_pct.quantile(.05),mean_trade_p50=z.mean_pct.median(),trades_p50=z.trades.median(),sharpe_p50=z.sharpe.median(),unresolved_total=z.unresolved.sum()))
            dump(pd.DataFrame(rows),'price_scenarios.csv');dump(pd.DataFrame(details),'price_paths.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','ingest','evaluate','synthetic']);p.add_argument('--paths',type=int,default=24);p.add_argument('--horizon',type=int,default=126);args=p.parse_args()
    freeze()
    if args.action=='ingest':ingest()
    elif args.action=='evaluate':evaluate()
    elif args.action=='synthetic':synthetic(args.paths,args.horizon)
