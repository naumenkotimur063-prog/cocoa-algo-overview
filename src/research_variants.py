"""Frozen, order-free strategy experiments. No broker or live execution imports.

Prices in the candle engine are execution PROXIES. Quote and news variants fail
closed without their required observations. All timestamps are naive Moscow time.
"""
from dataclasses import dataclass, asdict, replace
from datetime import datetime
import hashlib, json
import numpy as np
import pandas as pd
from src.specs import SPECS, OBSERVED_SIDE_PCT
from src.session_clock import leader_window, leader_closed, CalendarUnavailable

DAY0, DAY1 = 420, 1430
NM = DAY1-DAY0
SEED = 2026110518

@dataclass(frozen=True)
class Rule:
    key: str
    name: str
    asset: str
    hypothesis: str
    parent: str
    kind: str = 'dawn'
    signal: str = 'morning'
    entry: int = 660
    relative_entry: int | None = None
    exit: str = 'close'
    vwap: bool = False
    hold: int = 600
    stop: bool = False
    rvol: bool = False
    book: bool = False
    news: bool = False
    quotes: bool = False

BASES = [
    Rule('cf_hybrid','Рассвет гибрид','COFFEE','baseline','',signal='hybrid'),
    Rule('cf_evening','Рассвет с вечера','COFFEE','baseline','',signal='evening'),
    Rule('cc_early','Рассвет рано до ICE','COCOA','baseline','',entry=630,exit='ice'),
    Rule('cc_regular','Рассвет до ICE','COCOA','baseline','',exit='ice'),
    Rule('oj_quiet','Тишина 1.5%','ORANGE','baseline','',kind='quiet'),
    Rule('oj_orb','ORB ICE 30','ORANGE','baseline','',kind='orb'),
]
RULES = BASES + [
    replace(BASES[0],key='cf_night',name='Призма ночи',hypothesis='H1',parent='cf_hybrid',signal='night'),
    replace(BASES[0],key='cf_morning',name='Утренний луч',hypothesis='H1',parent='cf_hybrid',signal='morning'),
    replace(BASES[1],key='cf_vwap',name='Вечерний маяк',hypothesis='E1',parent='cf_evening',vwap=True),
    replace(BASES[2],key='cc_phase60',name='Восход за час',hypothesis='C1',parent='cc_early',relative_entry=-60),
    replace(BASES[2],key='cc_phase30',name='Восход за полчаса',hypothesis='C1',parent='cc_early',relative_entry=-30),
    replace(BASES[3],key='cc_harbor',name='Тихая гавань',hypothesis='C2',parent='cc_regular',exit='open60'),
    replace(BASES[4],key='oj_hourglass',name='Песочные часы',hypothesis='T2',parent='oj_quiet',hold=60),
    replace(BASES[4],key='oj_sieve',name='Сито ликвидности',hypothesis='T1',parent='oj_quiet',book=True),
    replace(BASES[5],key='oj_pulse',name='Пульс пробоя',hypothesis='O1',parent='oj_orb',rvol=True),
    replace(BASES[5],key='oj_border',name='Защитный рубеж',hypothesis='O2',parent='oj_orb',stop=True),
    replace(BASES[5],key='oj_sprint',name='Часовой спринт',hypothesis='O2',parent='oj_orb',hold=60),
    replace(BASES[4],key='oj_news_quiet',name='Штиль новостей',hypothesis='N0',parent='oj_quiet',news=True),
    replace(BASES[5],key='oj_news_orb',name='Новостной фарватер',hypothesis='N0',parent='oj_orb',news=True),
] + [replace(r,key=r.key+'_mid',name=r.name+' — Чистая цена',hypothesis='Q0',parent=r.key,quotes=True) for r in BASES]

def registry_hash():
    return hashlib.sha256(json.dumps([asdict(r) for r in RULES],sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def normalize(b):
    b=b.copy()
    if b.empty: return b
    b['begin']=pd.to_datetime(b.begin)
    if b.begin.dt.tz is not None: b['begin']=b.begin.dt.tz_convert('Europe/Moscow').dt.tz_localize(None)
    b=b.sort_values(['begin','secid']).drop_duplicates(['begin','secid'],keep='last')
    if b.begin.duplicated().any(): raise ValueError('More than one contract per minute: choose a causal front first')
    for col in ['open','high','low','close','volume']: b[col]=pd.to_numeric(b[col],errors='coerce')
    ok=(b.low>0)&(b.high>=b[['open','close','low']].max(axis=1))&(b.low<=b[['open','close']].min(axis=1))&(b.volume>=0)
    if not ok.all(): raise ValueError(f'Invalid OHLC rows: {(~ok).sum()}')
    return b

class Day:
    def __init__(self, date, bars):
        self.date=pd.Timestamp(date)
        self.a={k:np.full(NM,np.nan) for k in ['open','high','low','close','volume']}
        m=(bars.begin.dt.hour*60+bars.begin.dt.minute-DAY0).to_numpy()
        keep=(m>=0)&(m<NM);m=m[keep]
        for k in self.a: self.a[k][m]=bars.loc[keep,k].to_numpy()
        self.traded=np.isfinite(self.a['close']) & (np.nan_to_num(self.a['volume'])>0)
        self.secid=str(bars.secid.iloc[-1])
        self.first=int(np.flatnonzero(self.traded)[0]+DAY0) if self.traded.any() else DAY1

    def before(self, minute, age=1440):
        end=min(NM,max(0,minute-DAY0));ids=np.flatnonzero(self.traded[:end])
        if not len(ids) or minute-(ids[-1]+DAY0+1)>age:return np.nan
        return float(self.a['close'][ids[-1]])

    def at(self, minute, delay=10):
        # First actual trade at/after a scheduled execution, never an old last.
        lo=max(0,minute-DAY0);hi=min(NM,lo+delay+1)
        ids=np.flatnonzero(self.traded[lo:hi])
        if not len(ids):return None
        i=lo+ids[0];return int(i+DAY0),float(self.a['open'][i])

    def vwap(self, minute, width=10):
        lo=max(0,minute-width-DAY0);hi=min(NM,minute-DAY0)
        v=self.a['volume'][lo:hi];p=self.a['close'][lo:hi]
        ok=np.isfinite(p)&(v>0)
        return float(np.sum(p[ok]*v[ok])/v[ok].sum()) if ok.any() else np.nan

def zvalue(value, history):
    h=np.array(history[-60:],float);h=h[np.isfinite(h)]
    return (value-h.mean())/h.std(ddof=1) if len(h)>=20 and h.std(ddof=1)>0 else np.nan

def fresh_book_gate(quote, book, now):
    """T1 fixed ex-ante gate. Age belongs to BBO, not old unchanged depth rows."""
    try:
        ts=pd.Timestamp(quote['timestamp']);now=pd.Timestamp(now)
        age=(now-ts).total_seconds();bid=float(quote['bid']);ask=float(quote['ask']);tick=float(quote['tick'])
        buy=sum(float(x[1]) for x in sorted(book['bids'],reverse=True)[:5])
        sell=sum(float(x[1]) for x in sorted(book['asks'])[:5])
        return 0<=age<=60 and 0<bid<ask and ask-bid<=2.001*tick and min(buy,sell)>=3 and abs(buy-sell)/(buy+sell)<=.6
    except (KeyError,ValueError,TypeError,ZeroDivisionError):return False

def event_gate(events, now, covered):
    """PIT publication calendar. An unknown calendar is not a no-event day."""
    if not covered:return False
    now=pd.Timestamp(now)
    for e in events:
        if pd.Timestamp(e['known_at'])<=now and abs((pd.Timestamp(e['time'])-now).total_seconds())<=3600:return False
    return True

def trade(day,rule,signal_min,entry_min,entry,exit_min,side,reason,extra=0.,passive_in=False,passive_out=False):
    sp=SPECS[rule.asset];out=day.at(exit_min)
    source='next_trade_open';age=0
    if out is None and not getattr(day,'strict_exit',False):
        # The last-price historical baseline is explicitly a PROXY. Keeping the
        # trade prevents profitable complete-case selection on sparse closes.
        p=day.before(exit_min+1)
        if np.isfinite(p):
            ids=np.flatnonzero(day.traded[:min(NM,exit_min-DAY0+1)])
            age=int((exit_min-(ids[-1]+DAY0))*60)
            out=(exit_min,p);source='stale_last_proxy'
    if out is None:
        return dict(date=str(day.date.date()),key=rule.key,secid=day.secid,signal_min=int(signal_min),entry_min=int(entry_min),exit_min=exit_min,entry=entry,exit=np.nan,side=side,net=np.nan,status='unresolved_exit',reason=reason)
    e,p=out
    # Half-tick per market leg is applied explicitly; commission on both notionals.
    ep=entry if passive_in else entry+side*sp.tick*.5
    xp=p if passive_out else p-side*sp.tick*.5
    gross=side*(xp/ep-1)*100
    fee=OBSERVED_SIDE_PCT*100*(1+xp/ep)
    return dict(date=str(day.date.date()),key=rule.key,secid=day.secid,signal_min=int(signal_min),entry_min=int(entry_min),exit_min=int(e),entry=ep,exit=xp,side=side,gross=gross,commission_pct=fee,net=gross-fee-extra,status='closed',reason=reason,exit_price_source=source,exit_price_age_s=age)

def quiet_day(day,rule,opening,depth=2,extra=0.):
    sp=SPECS[rule.asset];weekend=day.date.weekday()>=5
    lo,hi,end=(540,1410,1424) if weekend else (540,opening-60,opening-1)
    if hi<=lo:return []
    rows=[];available=lo
    for slot in range(lo,hi,5):
        if slot<available:continue
        ref=day.before(slot)
        if not np.isfinite(ref):continue
        up=np.ceil(ref*1.015/sp.tick-1e-9)*sp.tick
        dn=np.floor(ref*.985/sp.tick+1e-9)*sp.tick
        a=max(0,slot-DAY0);b=min(NM,min(slot+60,end)-DAY0)
        hh=day.a['high'][a:b];ll=day.a['low'][a:b];ok=day.traded[a:b]
        u=np.flatnonzero(ok&(hh>=up+depth*sp.tick));v=np.flatnonzero(ok&(ll<=dn-depth*sp.tick))
        fu=a+u[0] if len(u) else 9999;fd=a+v[0] if len(v) else 9999
        if fu==fd:
            # Ambiguous simultaneous fill cancels this pair and consumes its lifetime.
            available=min(slot+60,end);continue
        f=min(fu,fd)
        if f>=NM:available=min(slot+60,end);continue
        side=1 if fd<fu else -1;entry=dn if side>0 else up
        # The original target is the anchor (return to posting price), not a new optimized level.
        exit_m=min(f+DAY0+rule.hold,end);tp=np.nan
        for j in range(f+1,min(exit_m-DAY0,NM-1)+1):
            if day.traded[j] and ((day.a['high'][j]>=ref+depth*sp.tick) if side>0 else (day.a['low'][j]<=ref-depth*sp.tick)):
                exit_m=j+DAY0;tp=ref;break
        rr=trade(day,rule,slot,f+DAY0,entry,exit_m,side,'target' if np.isfinite(tp) else 'time',extra,passive_in=True)
        if np.isfinite(tp):
            rr.update(exit=tp,exit_min=exit_m,gross=side*(tp/entry-1)*100,commission_pct=OBSERVED_SIDE_PCT*100*(1+tp/entry),status='closed')
            rr['net']=rr['gross']-rr['commission_pct']-extra
        rows.append(rr);available=rr['exit_min']+1
    return rows

def orb_day(day,rule,opening,past_volumes,depth=2,extra=0.):
    sp=SPECS[rule.asset];a=opening-DAY0;b=a+30
    if not 0<=a<b<NM:return []
    h=day.a['high'][a:b];l=day.a['low'][a:b]
    if not np.isfinite(h).any() or not np.isfinite(l).any():return []
    hi=np.nanmax(h)+sp.tick;lo=np.nanmin(l)-sp.tick
    for f in range(b,1424-DAY0):
        if not day.traded[f]:continue
        u=day.a['high'][f]>=hi;v=day.a['low'][f]<=lo
        if u and v:return []
        if not u and not v:continue
        # Volume filter is evaluated before this bar: same-time cumulative PRIOR volumes.
        if rule.rvol:
            past=[x[f] for x in past_volumes[-20:] if np.isfinite(x[f])]
            current=np.nansum(day.a['volume'][:f])
            if len(past)<10 or np.median(past)<=0 or current/np.median(past)<1.5:return []
        side=1 if u else -1
        entry=max(hi,day.a['open'][f])+sp.tick if u else min(lo,day.a['open'][f])-sp.tick
        end=min(1424,f+DAY0+rule.hold) if rule.hold<600 else 1424
        rr=trade(day,rule,opening+30,f+DAY0,entry,end,side,'time',extra)
        if rule.stop:
            sl=lo if side>0 else hi
            for j in range(f,min(NM,end-DAY0+1)):
                if day.traded[j] and ((day.a['low'][j]<=sl) if side>0 else (day.a['high'][j]>=sl)):
                    xp=min(sl,day.a['open'][j])-sp.tick if side>0 else max(sl,day.a['open'][j])+sp.tick
                    ep=rr['entry'];gross=side*(xp/ep-1)*100;fee=OBSERVED_SIDE_PCT*100*(1+xp/ep)
                    rr.update(exit=xp,exit_min=j+DAY0,gross=gross,commission_pct=fee,net=gross-fee-extra,reason='opposite_border',status='closed');break
        return [rr]
    return []

def replay(bars,asset,rules=None,depth=2,extra=0.,fresh_age=1440,strict_exit=False):
    bars=normalize(bars)
    days=(Day(date,b) for date,b in bars.groupby(bars.begin.dt.normalize(),sort=True))
    return replay_days(days,asset,rules,depth,extra,fresh_age,strict_exit)

def replay_days(days,asset,rules=None,depth=2,extra=0.,fresh_age=1440,strict_exit=False):
    """The same engine for historical, generated and observed calendar days."""
    rules=[r for r in (RULES if rules is None else rules) if r.asset==asset]
    active=[r for r in rules if not(r.book or r.news or r.quotes)]
    hist={r.key:[] for r in active};history_vol=[];prev=None;prev_ice=np.nan;prev_vwap=np.nan
    out=[];audit=[]
    for d in days:
        d.strict_exit=strict_exit
        date=d.date
        try:op,cl=leader_window(asset,date.date());calendar_ok=True
        except CalendarUnavailable:op,cl=0,0;calendar_ok=False
        closed=leader_closed(date.date());same=prev is not None and prev.secid==d.secid and (date-prev.date).days<=4
        for r in active:
            if not calendar_ok:
                audit.append(dict(date=str(date.date()),key=r.key,status='calendar_unknown'));continue
            if r.kind!='quiet' and closed:continue
            if r.kind=='quiet':out.extend(quiet_day(d,r,op,depth,extra));continue
            if r.kind=='orb':out.extend(orb_day(d,r,op,history_vol,depth,extra));continue
            cut=op+r.relative_entry if r.relative_entry is not None else r.entry
            price=d.before(cut,fresh_age)
            first=d.a['open'][d.first-DAY0] if d.first<cut else np.nan
            morning=(price/first-1)*100 if first>0 else np.nan
            anchor=prev_vwap if r.vwap else prev_ice
            eve=(price/anchor-1)*100 if same and anchor>0 else np.nan
            night=(first/anchor-1)*100 if same and anchor>0 else np.nan
            if r.signal=='hybrid':
                # Preserve the existing averaging of two z scores, including overlap.
                hm=hist.setdefault(r.key+'_m',[]);he=hist.setdefault(r.key+'_e',[])
                z=(zvalue(morning,hm)+zvalue(eve,he))/2
                if np.isfinite(morning):hm.append(morning)
                if np.isfinite(eve):he.append(eve)
            else:
                value={'morning':morning,'evening':eve,'night':night}[r.signal]
                z=zvalue(value,hist[r.key])
                if np.isfinite(value):hist[r.key].append(value)
            side=-1 if z>.75 else 1 if z<-.75 else 0
            if side==0:continue
            ent=d.at(cut,5)
            if ent is None:
                audit.append(dict(date=str(date.date()),key=r.key,status='no_fresh_entry'));continue
            target=cl-1 if r.exit=='ice' else op+60 if r.exit=='open60' else 1424
            if target<=ent[0]:continue
            rr=trade(d,r,cut,*ent,target,side,'scheduled',extra);rr['z']=z;out.append(rr)
        # Same-time cumulative volume records include ONLY already completed earlier days.
        history_vol.append(np.r_[0,np.cumsum(np.nan_to_num(d.a['volume']))[:-1]])
        prev=d;prev_ice=d.before(cl) if calendar_ok else np.nan;prev_vwap=d.vwap(cl) if calendar_ok else np.nan
    columns=['date','key','secid','signal_min','entry_min','exit_min','entry','exit','side','gross','commission_pct','net','status','reason','z','exit_price_source','exit_price_age_s']
    return pd.DataFrame(out,columns=columns),pd.DataFrame(audit,columns=['date','key','status'])

def risk_quantity(capital,margin,loss_per_contract,reserve=.4,risk_fraction=.01,cap=1):
    if not all(np.isfinite([capital,margin,loss_per_contract])) or min(capital,margin,loss_per_contract)<=0:return 0
    return max(0,min(cap,int(capital*(1-reserve)//margin),int(capital*risk_fraction//loss_per_contract)))
