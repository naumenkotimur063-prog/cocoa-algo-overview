"""Snapshot-only paper state machine. This module cannot contact a broker.

Virtual passive fills are penetration assumptions, not measured queue fills.
Restart never creates orders/signals from a time before the research start.
"""
import math
from dataclasses import replace
import numpy as np
import pandas as pd
from src.research_variants import RULES, DAY0, Day, fresh_book_gate, replay
from src.session_clock import leader_window, leader_closed, CalendarUnavailable
from src.specs import SPECS, OBSERVED_SIDE_PCT
from src.research_news import permits_entry,SCOPE as NEWS_SCOPE

def minute(t):return t.hour*60+t.minute

def advance(state,rule,bars,quote,book,now,started,news_calendar=None):
    """Pure transition -> event dictionaries. State is separate for every rule."""
    now=pd.Timestamp(now);started=pd.Timestamp(started);today=now.tz_convert('Europe/Moscow').tz_localize(None).normalize()
    local=now.tz_convert('Europe/Moscow').tz_localize(None);m=minute(local)
    events=[];sp=SPECS[rule.asset]
    def emit(kind,**kw):events.append(dict(known_at=now.isoformat(),key=rule.key,kind=kind,**kw))
    def skip(reason):
        if state.get('skip_reason')!=reason:emit('skip',reason=reason);state['skip_reason']=reason
    try:
        bid=float(quote['bid']);ask=float(quote['ask']);last=float(quote['last']);age=(now-pd.Timestamp(quote['timestamp'])).total_seconds()
    except (KeyError,ValueError,TypeError):skip('missing_quote');return events
    if not(0<bid<ask and math.isfinite(bid+ask+last) and 0<=age<=60):skip('stale_or_invalid_quote');return events
    if state.get('position'):
        p=state['position'];side=p['side'];xp=bid if side>0 else ask
        if p.get('symbol') and quote.get('symbol')!=p['symbol']:
            skip('position_quote_contract_mismatch');return events
        t=local
        target=p.get('target');stop=p.get('stop')
        reason=''
        if target and ((bid>=target+2*sp.tick) if side>0 else (ask<=target-2*sp.tick)):xp=target;reason='target_penetration_assumption'
        if stop and ((bid<=stop) if side>0 else (ask>=stop)):reason='stop_at_available_quote'
        deadline=pd.Timestamp(p['deadline'])
        if not reason and t>=deadline:reason='time_at_available_quote'
        if reason:
            ep=p['entry'];fee=OBSERVED_SIDE_PCT*100*(1+xp/ep);net=side*(xp/ep-1)*100-fee
            emit('paper_exit',entry=ep,exit=xp,side=side,net_pct=net,entry_at=p['entry_at'],reason=reason,deadline=deadline.isoformat(),exit_delay_s=max(0,(t-deadline).total_seconds()))
            state['position']=None;state['available_at']=(local+pd.Timedelta(minutes=1)).isoformat()
        return events
    date=str(today.date())
    if state.get('date')!=date:
        state.update(date=date,pending=None,done=False,skip_reason=None)
    try:op,cl=leader_window(rule.asset,today.date())
    except CalendarUnavailable:skip('calendar_unknown');return events
    if rule.news:
        if news_calendar is None:skip('PIT_event_calendar_not_covered');return events
        permitted,reason=permits_entry(news_calendar,now.to_pydatetime())
        if not permitted:
            if state.get('pending'):state['pending']=None;emit('paper_cancel',reason=reason,news_scope=NEWS_SCOPE)
            skip(reason);return events
    if rule.quotes and rule.kind!='quiet':
        # The caller supplies observed mid bars for these models. Do not mix
        # historical last-price anchors into the mid signal's warmup.
        if bars.empty:skip('mid_history_warmup_not_available');return events
        prior=bars[bars.begin<today].begin.dt.normalize().nunique()
        if prior<20:skip('mid_history_warmup_not_available');return events
    bb=bars[(bars.begin>=today)&(bars.begin<local.floor('min'))]
    if not len(bb):skip('no_completed_bars');return events
    d=Day(today,bb)
    if rule.kind!='quiet' and leader_closed(today.date()):return events
    def enter(side,entry,deadline,signal_at,**extra):
        if rule.news:extra['news_scope']=NEWS_SCOPE
        state['position']=dict(side=int(side),entry=float(entry),entry_at=now.isoformat(),deadline=deadline.isoformat(),**extra)
        if quote.get('symbol'):state['position']['symbol']=quote['symbol']
        emit('paper_entry',side=int(side),entry=float(entry),signal_at=signal_at,deadline=deadline.isoformat(),model='BBO_snapshot_paper; no queue measurement',**extra)
    if rule.kind=='quiet':
        weekend=today.weekday()>=5;end=1424 if weekend else op-1;stop_post=1410 if weekend else op-60
        pending=state.get('pending')
        if pending:
            if local>=pd.Timestamp(pending['expires']) or m>=end:
                state['pending']=None;emit('paper_cancel',reason='lifetime');return events
            buy=ask<=pending['buy']-2*sp.tick;sell=bid>=pending['sell']+2*sp.tick
            if buy!=sell:
                side=1 if buy else -1;ep=pending['buy'] if buy else pending['sell']
                deadline=min(local+pd.Timedelta(minutes=rule.hold),today+pd.Timedelta(minutes=end))
                target=float(np.ceil(pending['anchor']/sp.tick)*sp.tick) if side>0 else float(np.floor(pending['anchor']/sp.tick)*sp.tick)
                enter(side,ep,deadline,pending['posted_at'],target=target,fill_assumption='BBO crossed limit by2ticks; queue unknown')
                state['pending']=None
            return events
        if not 540<=m<stop_post or m%5!=0:return events
        if local<pd.Timestamp(state.get('available_at','2000-01-01')):return events
        slot=today+pd.Timedelta(minutes=m)
        # No late posting after a restart, no retrospective pairing.
        if slot.tz_localize('Europe/Moscow').tz_convert('UTC')<started:return events
        if state.get('last_slot')==slot.isoformat():return events
        state['last_slot']=slot.isoformat()
        q=dict(quote,tick=sp.tick)
        if rule.book and not fresh_book_gate(q,book,now):skip('book_filter');return events
        ref=(bid+ask)/2 if rule.quotes else last
        pending=dict(anchor=ref,buy=float(np.floor(ref*.985/sp.tick)*sp.tick),sell=float(np.ceil(ref*1.015/sp.tick)*sp.tick),posted_at=now.isoformat(),expires=(slot+pd.Timedelta(minutes=60)).isoformat())
        state['pending']=pending;emit('paper_pair',**pending);return events
    if state.get('done'):return events
    if rule.kind=='dawn':
        cut=op+rule.relative_entry if rule.relative_entry is not None else rule.entry
        scheduled=today+pd.Timedelta(minutes=cut)
        if m<cut:return events
        if m>cut+1 or scheduled.tz_localize('Europe/Moscow').tz_convert('UTC')<started:
            state['done']=True;skip('entry_window_missed');return events
        # Shared bar rules create the signal. Its historical exit may be unresolved.
        signal_rule=replace(rule,quotes=False) if rule.quotes else rule
        t,_=replay(bars,rule.asset,rules=[signal_rule]);v=t[(t.date==date)&t.key.eq(rule.key)]
        if not len(v):return events
        row=v.iloc[-1];side=int(row.side);entry=ask if side>0 else bid
        end=cl-1 if rule.exit=='ice' else op+60 if rule.exit=='open60' else 1424
        state['done']=True;enter(side,entry,today+pd.Timedelta(minutes=end),scheduled.isoformat(),signal_z=float(row.z));return events
    if rule.kind=='orb':
        cut=op+30
        if m>=1424:state['done']=True;skip('entry_after_flat_deadline');return events
        if m<cut:return events
        if today+pd.Timedelta(minutes=cut)<started.tz_convert('Europe/Moscow').tz_localize(None):state['done']=True;skip('range_formed_before_start');return events
        a=op-DAY0;b=a+30
        if not 0<=a<b<len(d.traded):skip('range_unavailable');return events
        if not np.isfinite(d.a['high'][a:b]).any():skip('range_unavailable');return events
        hi=float(np.nanmax(d.a['high'][a:b])+sp.tick);lo=float(np.nanmin(d.a['low'][a:b])-sp.tick)
        buy=bid>=hi;sell=ask<=lo
        if buy==sell:return events
        if rule.rvol:
            vals=[]
            for date,g in bars[bars.begin<today].groupby(bars.begin.dt.normalize()):
                mm=g.begin.dt.hour*60+g.begin.dt.minute;vals.append(float(g.loc[mm<m,'volume'].sum()))
            current=float(bb.loc[(bb.begin.dt.hour*60+bb.begin.dt.minute)<m,'volume'].sum())
            if len(vals)<10 or np.median(vals[-20:])<=0 or current/np.median(vals[-20:])<1.5:
                state['done']=True;skip('RVOL_filter_first_break');return events
        side=1 if buy else -1;entry=ask if buy else bid;end=min(1424,m+rule.hold) if rule.hold<600 else 1424
        extra=dict(stop=lo if buy else hi) if rule.stop else {}
        state['done']=True;enter(side,entry,today+pd.Timedelta(minutes=end),(today+pd.Timedelta(minutes=cut)).isoformat(),**extra)
    return events
