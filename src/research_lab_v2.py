"""Frozen research-only intraday hypotheses. No network/order/state writes."""
from dataclasses import dataclass,asdict
import hashlib,json
import numpy as np
import pandas as pd
from src.research_variants import Day,Rule,DAY0,NM,normalize,trade
from src.session_clock import leader_window,leader_closed,CalendarUnavailable
from src.specs import SPECS

FAMILIES={'median':'Медианный якорь','confirm':'Обратный шаг','volguard':'Барометр','trend':'Утренний поток','closebreak':'Подтверждённый импульс'}
@dataclass(frozen=True)
class Model:
    key:str
    name:str
    asset:str
    family:str
MODELS=[Model(a.lower()+'_'+f,n,a,f) for a in ['COFFEE','COCOA','ORANGE'] for f,n in FAMILIES.items()]
PARAMETERS=dict(window=60,min_history=20,z_threshold=1.,mad_factor=1.4826,entry=660,confirmation=5,efficiency=.35,vol_quantile=.9,orb_minutes=30,orb_hold=60,signal_max_age_minutes=5,entry_max_delay_minutes=5)
def digest():return hashlib.sha256(json.dumps(dict(models=[asdict(m) for m in MODELS],parameters=PARAMETERS),sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def features(d,cut=660):
    p=d.before(cut,5)
    ids=np.flatnonzero(d.traded[:cut-DAY0])
    if len(ids)<10 or d.first>=cut or not np.isfinite(p):return None
    first=d.a['open'][ids[0]]
    path=np.r_[first,d.a['close'][ids]]
    increments=np.diff(np.log(path))
    rv=float(np.sqrt(np.sum(increments**2)))
    efficiency=float(abs(np.log(p/first))/(np.abs(increments).sum()+1e-15))
    return dict(move=(p/first-1)*100,rv=rv,efficiency=efficiency,price=p)

def replay_v2(bars,asset,strict=False,threshold=1.):
    bars=normalize(bars);models=[m for m in MODELS if m.asset==asset]
    history=[];volumes=[];out=[];audit=[]
    for day,b in bars.groupby(bars.begin.dt.normalize(),sort=True):
        d=Day(day,b);d.strict_exit=strict
        try:opening,closing=leader_window(asset,day.date())
        except CalendarUnavailable:
            audit.append(dict(date=str(day.date()),reason='calendar_unknown'));continue
        if leader_closed(day.date()):continue
        f=features(d)
        hist=np.array(history[-60:]);vs=np.array(volumes[-60:])
        med=np.median(hist) if len(hist)>=20 else np.nan
        mad=1.4826*np.median(abs(hist-med)) if len(hist)>=20 else np.nan
        z=(f['move']-med)/mad if f and mad>0 else np.nan
        for model in models:
            rule=Rule(model.key,model.name,asset,'v2','')
            if model.family=='closebreak':
                a=opening-DAY0;b=a+30
                if not 0<=a<b<NM:continue
                ids=np.flatnonzero(d.traded[a:b])+a
                if len(ids)<10:continue
                hi=np.max(d.a['high'][ids]);lo=np.min(d.a['low'][ids]);tick=SPECS[asset].tick
                for j in range(b,1424-DAY0):
                    if not d.traded[j]:continue
                    side=1 if d.a['close'][j]>=hi+tick else -1 if d.a['close'][j]<=lo-tick else 0
                    if not side:continue
                    signal=j+DAY0+1 # bar close known at next minute
                    ent=d.at(signal,5)
                    if ent and ent[0]<1424:
                        row=trade(d,rule,signal,*ent,min(ent[0]+60,1424),side,'confirmed_close_break')
                        row['feature_z']=np.nan;out.append(row)
                    break # first signal only, never choose later winner
                continue
            if not f or not np.isfinite(z) or abs(z)<threshold:continue
            side=-1 if z>0 else 1;cut=660
            if model.family=='confirm':
                recent=d.before(665,1)
                if not np.isfinite(recent) or side*(recent-f['price'])<=0:continue
                cut=665
            if model.family=='volguard' and (len(vs)<20 or f['rv']>np.quantile(vs,.9)):continue
            if model.family=='trend':
                if f['efficiency']<.35:continue
                side=1 if f['move']>0 else -1
            ent=d.at(cut,5)
            end=closing-1 if asset=='COCOA' else 1424
            if not ent or ent[0]>=end:continue
            row=trade(d,rule,cut,*ent,end,side,model.family)
            row['feature_z']=z;out.append(row)
        # Today's feature is admitted only AFTER today's decisions.
        if f:history.append(f['move']);volumes.append(f['rv'])
    cols=['date','key','secid','signal_min','entry_min','exit_min','entry','exit','side','gross','commission_pct','net','status','reason','exit_price_source','exit_price_age_s','feature_z']
    return pd.DataFrame(out,columns=cols),pd.DataFrame(audit,columns=['date','reason'])
