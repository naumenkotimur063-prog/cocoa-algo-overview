"""Paper-only V2 adapter. No broker client, no trading credentials."""
import math
import pandas as pd
from src.research_lab_v2 import replay_v2
from src.research_contracts import entry_permitted
from src.session_clock import leader_window,CalendarUnavailable
from src.specs import OBSERVED_SIDE_PCT

SELECTED=('coffee_median','coffee_volguard','cocoa_median','cocoa_confirm','cocoa_volguard')

def advance(state,model,bars,quote,now,started,metadata):
    now=pd.Timestamp(now);local=now.tz_convert('Europe/Moscow').tz_localize(None)
    day=local.normalize();minute=local.hour*60+local.minute;events=[]
    def skip(reason):state['status']=reason;return events
    try:
        age=(now-pd.Timestamp(quote['timestamp'])).total_seconds()
        bid=float(quote['bid']);ask=float(quote['ask']);symbol=quote['symbol']
        if not(0<=age<=60 and math.isfinite(bid+ask) and 0<bid<ask):return skip('stale_quote')
    except (KeyError,ValueError,TypeError):return skip('missing_quote')
    pos=state.get('position')
    if pos:
        if symbol!=pos['symbol']:return skip('held_contract_quote_missing')
        if local>=pd.Timestamp(pos['deadline']):
            xp=bid if pos['side']>0 else ask;ep=pos['entry']
            net=pos['side']*(xp/ep-1)*100-OBSERVED_SIDE_PCT*100*(1+xp/ep)
            events.append(dict(kind='paper_exit',key=model.key,known_at=now.isoformat(),entry_at=pos['entry_at'],entry=ep,exit=xp,side=pos['side'],symbol=symbol,net_pct=net,delay_seconds=(local-pd.Timestamp(pos['deadline'])).total_seconds()))
            state['position']=None;state['status']='closed'
        return events
    if state.get('date')!=str(day.date()):state.update(date=str(day.date()),done=False)
    if state.get('done'):return events
    cut=665 if model.family=='confirm' else 660
    scheduled=day+pd.Timedelta(minutes=cut)
    if scheduled.tz_localize('Europe/Moscow').tz_convert('UTC')<pd.Timestamp(started):
        state['done']=True;return skip('started_after_signal')
    if minute<cut:return skip('waiting_entry_window')
    if minute>cut+5:state['done']=True;return skip('entry_window_missed')
    if not entry_permitted(metadata,model.asset,symbol,now.to_pydatetime()):return skip('contract_expiry_or_metadata')
    if bars is None or bars.empty:return skip('bars_missing')
    safe=bars[bars.begin+pd.Timedelta(minutes=1)<=local]
    today=safe[safe.begin>=day]
    if today.empty or today.secid.nunique()!=1 or today.secid.iloc[-1]!=symbol.split('@')[0]:return skip('bars_contract_mismatch')
    if model.family in ('short120','loweff','liquid'):
        from src.research_lab_v3 import replay_v3
        t,_=replay_v3(safe,model.asset)
    else:
        t,_=replay_v2(safe,model.asset)
    t=t[(t.date==str(day.date()))&(t.key==model.key)]
    if t.empty:return skip('no_signal_or_waiting_completed_entry_bar')
    row=t.iloc[0]
    try:_,closing=leader_window(model.asset,day.date())
    except CalendarUnavailable:return skip('calendar_unknown')
    deadline=day+pd.Timedelta(minutes=780 if model.family=='short120' else closing-1 if model.asset=='COCOA' else 1424)
    side=int(row.side);entry=ask if side>0 else bid
    state['position']=dict(entry_at=now.isoformat(),entry=entry,side=side,symbol=symbol,deadline=deadline.isoformat())
    state['done']=True;state['status']='open'
    events.append(dict(kind='paper_entry',key=model.key,known_at=now.isoformat(),signal_at=scheduled.isoformat(),**state['position']))
    return events
