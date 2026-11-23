"""New fixed hypotheses on duration, path efficiency and prior-time volume."""
from dataclasses import asdict
import json,hashlib
import numpy as np
import pandas as pd
from src.research_lab_v2 import Model,replay_v2,features
from src.research_variants import Day,Rule,trade,normalize,DAY0
from src.session_clock import leader_window,leader_closed,CalendarUnavailable
FAMILIES={'short120':'Двухчасовой возврат','loweff':'Шумовой якорь','liquid':'Объёмный якорь'}
MODELS=[Model(a.lower()+'_'+f,n,a,f) for a in ['COFFEE','COCOA','ORANGE'] for f,n in FAMILIES.items()]
PARAMETERS=dict(parent='v2_median',short_exit_minute=780,max_efficiency=.10,min_relative_volume=1.,volume_window=60,min_volume_history=20)
def digest():return hashlib.sha256(json.dumps(dict(models=[asdict(m) for m in MODELS],parameters=PARAMETERS),sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def replay_v3(bars,asset,strict=False,threshold=1.):
    b=normalize(bars);parent,audit=replay_v2(b,asset,strict=strict,threshold=threshold)
    parent=parent[parent.key.eq(asset.lower()+'_median')]
    entries={r.date:r for r in parent.itertuples(index=False)};history=[];out=[]
    for date,g in b.groupby(b.begin.dt.normalize(),sort=True):
        try:_,closing=leader_window(asset,date.date())
        except CalendarUnavailable:continue
        if leader_closed(date.date()):continue
        d=Day(date,g);d.strict_exit=strict;f=features(d)
        if not f:continue
        volume=float(np.nansum(d.a['volume'][:660-DAY0]));prior=np.array(history[-60:])
        ref=float(np.median(prior)) if len(prior)>=20 else np.nan
        row=entries.get(str(date.date()))
        if row:
            for model in MODELS:
                if model.asset!=asset:continue
                if model.family=='loweff' and f['efficiency']>.1:continue
                if model.family=='liquid' and not(ref>0 and volume/ref>=1.):continue
                end=780 if model.family=='short120' else closing-1 if asset=='COCOA' else 1424
                ent=d.at(660,5)
                if ent is None:continue
                r=trade(d,Rule(model.key,model.name,asset,'v3',''),660,*ent,end,row.side,model.family)
                r.update(efficiency=f['efficiency'],rvol=volume/ref if ref>0 else np.nan)
                out.append(r)
        history.append(volume)
    cols=['date','key','secid','signal_min','entry_min','exit_min','entry','exit','side','gross','commission_pct','net','status','reason','exit_price_source','exit_price_age_s','efficiency','rvol']
    return pd.DataFrame(out,columns=cols),audit
