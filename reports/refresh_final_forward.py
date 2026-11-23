"""Read-only analysis of the downloaded 2026-11-04 server snapshot."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SNAP = ROOT / 'server_2026-11-04'
DATA = ROOT / 'final_analysis_2026-11-05' / 'data'
OUT = ROOT / 'final_analysis_2026-11-05'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(SNAP))
from src.specs import SPECS
from src.dawn_variants import VARIANTS

CUTOFF = '2026-11-04'
groups = []
quality = []

def add(name, family, asset, frame, since):
    frame = frame.copy()
    frame['strategy'], frame['family'], frame['asset'] = name, family, asset
    frame['since'] = since
    groups.append(frame)

for v in VARIANTS.values():
    p = DATA / f"dawn{v['sfx']}_journal.csv"
    d = pd.read_csv(p)
    quality.append({'file':p.name,'rows':len(d),'duplicates':int(d.duplicated(['date','asset']).sum())})
    for asset in v['assets']:
        g = d[d.asset == asset].copy()
        sp = SPECS[asset]
        g['day'] = g['date'].astype(str)
        g['observed'] = (g.bid.notna() & g.ask.notna()
                         & ~g.status.fillna('').str.contains('восстанов'))
        g['mode'] = np.where(g.observed, 'shadow', 'reconstructed_or_unverified')
        g['closed_trade'] = g.side.ne(0) & g.price_entry.notna() & g.price_exit.notna()
        g['rub1'] = g.side * (g.price_exit-g.price_entry) * sp.point_value - g.price_entry.map(sp.cost_rt)
        g['pct'] = g.rub1 / (g.price_entry*sp.point_value)*100
        g.loc[~g.closed_trade, ['rub1','pct']] = np.nan
        g['start'] = g.day + 'T' + ('10:30:20' if v['cut']==630 else '11:00:20')
        g['end'] = g['exit_at']
        g['valid'] = True
        g['sequential'] = True
        add(v['name'], 'dawn', asset, g, v['since'])

ambush_names = {'ambush_journal.csv':'ЗАСАДА', 'ambush_dawn_journal.csv':'ЗАСАДА НА РАССВЕТЕ',
 'ambush_scale_journal.csv':'ЗАСАДА ПО ШКАЛЕ', 'ambush_scale_late_journal.csv':'ЗАСАДА ПО ШКАЛЕ 11:45',
 'ambush_filter_journal.csv':'ЗАСАДА С ФИЛЬТРОМ'}

def sequential(g):
    """Reserve each selected slot even if it never filled. Never select by future profit."""
    chosen = pd.Series(False,index=g.index)
    for day, gg in g[g.valid].groupby('day'):
        free = pd.Timestamp.min
        for idx, r in gg.sort_values('start').iterrows():
            at = pd.Timestamp(r.start)
            if at < free:
                continue
            chosen.loc[idx] = True
            free = pd.Timestamp(r.end) if r.closed_trade and pd.notna(r.end) else at + pd.Timedelta(minutes=60)
    return chosen

for fname, label in ambush_names.items():
    d = pd.read_csv(DATA/fname)
    sp = SPECS['COCOA']
    d['valid'] = ~d.note.fillna('').str.startswith('прервано')
    d['closed_trade'] = d.fill_cross_at.notna() & d.exit_px_cross.notna() & d.side.ne(0)
    d['rub1'] = d.side*(d.exit_px_cross-d.limit_price)*sp.point_value-d.limit_price.map(lambda p: sp.cost_rt(p,True,False))
    d['pct'] = d.rub1/(d.limit_price*sp.point_value)*100
    d.loc[~d.closed_trade, ['rub1','pct']] = np.nan
    d['start'] = d.opened_at
    d['end'] = (pd.to_datetime(d.fill_cross_at,format='mixed')+pd.Timedelta(minutes=60)).astype('str')
    d['sequential'] = sequential(d)
    quality.append({'file':fname,'rows':len(d),'duplicates':int(d.duplicated('cycle_id').sum()),
                    'interrupted':int((~d.valid).sum()),'real_order_ids':int(d.real_order_id.notna().sum())})
    add(label,'ambush','COCOA',d,'2026-09-18')

for fname,label in [('dusk_journal.csv','ЗАКАТ'),('dusk_morning_journal.csv','ТИШИНА')]:
    d = pd.read_csv(DATA/fname)
    quality.append({'file':fname,'rows':len(d),'duplicates':int(d.duplicated(['asset','slot_at']).sum())})
    for asset,g in d.groupby('asset'):
        g=g.copy()
        g['valid']=~g.note.fillna('').str.startswith('прервано')
        g['closed_trade']=g.side.ne(0)&g.pnl_pct.notna()&g.exit_at.notna()
        g['rub1'],g['pct']=g.pnl_rub,g.pnl_pct
        g['start'],g['end']=g.slot_at,g.exit_at
        g['sequential']=sequential(g)
        add(label,'dusk',asset,g,'2026-09-20' if label=='ТИШИНА' else '2026-09-19')

d=pd.read_csv(DATA/'noon_journal.csv')
d['day']=d.date
d['valid']=True
d['closed_trade']=d.side.ne(0)&d.pnl_pct.notna()
d['rub1'],d['pct']=d.pnl_rub,d.pnl_pct
d['start'],d['end']=d.entry_at,d.exit_at
d['sequential']=True
add('ПОЛДЕНЬ','noon','COCOA',d,'2026-09-19')

keep=['strategy','family','asset','since','day','mode','closed_trade','rub1','pct','start','end','valid','sequential']
allrows=pd.concat([g.reindex(columns=keep) for g in groups],ignore_index=True)
allrows.to_csv(OUT/'normalized_cycles.csv',index=False)
summaries=[]
daily_frames=[]
rng=np.random.default_rng(20261104)

for (name,asset),g in allrows.groupby(['strategy','asset'],sort=False):
    since=g.since.iloc[0]
    for period,lo in [('all','2026-09-08'),('since_rules',since),('october','2026-10-01'),('recent','2026-10-15'),('independent','2026-09-21')]:
        hi='2026-10-31' if period=='october' else CUTOFF
        for mode in ['all','shadow','reconstructed']:
            base=g[g.valid & g.day.between(lo,hi)]
            if mode=='shadow': base=base[base['mode']=='shadow']
            if mode=='reconstructed': base=base[base['mode'].ne('shadow')]
            for selection in ['all_cycles','sequential']:
                b=base if selection=='all_cycles' else base[base.sequential]
                t=b[b.closed_trade].copy()
                daily=t.groupby('day')[['rub1','pct']].sum().reindex(sorted(b.day.unique()),fill_value=0)
                n=len(t); net=float(t.rub1.sum()); pos=float(t.loc[t.rub1>0,'rub1'].sum()); neg=float(-t.loc[t.rub1<0,'rub1'].sum())
                equity=np.r_[0,daily.rub1.cumsum().to_numpy()]
                dd=float((equity-np.maximum.accumulate(equity)).min())
                mean=float(t.pct.mean()) if n else None
                ci=[None,None]
                # Resample full days (including empty observed days), retaining within-day dependence.
                if n and len(daily)>1:
                    dayn=t.groupby('day').size().reindex(daily.index,fill_value=0).to_numpy()
                    idx=rng.integers(0,len(daily),size=(4000,len(daily)))
                    den=dayn[idx].sum(axis=1); num=daily.pct.to_numpy()[idx].sum(axis=1)
                    boot=num[den>0]/den[den>0]
                    ci=[float(v) for v in np.quantile(boot,[.025,.975])]
                summaries.append(dict(strategy=name,asset=asset,period=period,mode=mode,selection=selection,
                    from_date=b.day.min() if len(b) else None,to_date=b.day.max() if len(b) else None,
                    days=len(daily),slots=len(b),trades=n,net_rub1=net,mean_pct=mean,
                    sum_pct=float(t.pct.sum()),win_pct=float((t.rub1>0).mean()*100) if n else None,
                    profit_factor=pos/neg if neg else None,dd_rub1=dd,
                    worst_rub1=float(t.rub1.min()) if n else None,best_rub1=float(t.rub1.max()) if n else None,
                    ci_low=ci[0],ci_high=ci[1],net_without_best=net-float(t.rub1.max()) if n else 0))
                if period=='all' and mode=='all':
                    ddaily=daily.reset_index();ddaily['strategy']=name;ddaily['asset']=asset;ddaily['selection']=selection
                    daily_frames.append(ddaily)

s=pd.DataFrame(summaries)
s.to_csv(OUT/'summary.csv',index=False)
pd.concat(daily_frames,ignore_index=True).to_csv(OUT/'daily.csv',index=False)
pd.DataFrame(quality).to_csv(OUT/'quality.csv',index=False)
allrows[(allrows.day>CUTOFF)&allrows.closed_trade].to_csv(OUT/'partial_2026-11-04.csv',index=False)

def table(frame):
    cols=['strategy','asset','trades','net_rub1','mean_pct','win_pct','profit_factor','dd_rub1','ci_low','ci_high']
    return frame[cols].round(3).to_string(index=False)


print(s[(s.period=='independent')&(s['mode']=='shadow')&(s.selection=='sequential')][['strategy','asset','trades','net_rub1','mean_pct']].to_string(index=False))
