"""Causal contract selection for the isolated paper observer only."""
from datetime import date,datetime,timedelta,timezone
import requests

ASSETS=('COCOA','COFFEE','ORANGE')
POLICY_VERSION='prior3calendar_days_expiry_buffer2_v1'

def table(j,block):
    return [dict(zip(j[block]['columns'],row)) for row in j[block]['data']]

def fetch_snapshot(day):
    """Only public GET endpoints. Today's volume never enters selection."""
    base='https://iss.moex.com/iss'
    s=requests.Session();s.headers['User-Agent']='cocoa-research-observer/2'
    def get(path,params):
        r=s.get(base+path,params=dict(params,**{'iss.meta':'off'}),timeout=15);r.raise_for_status();return r.json()
    securities=table(get('/engines/futures/markets/forts/securities.json',{}),'securities')
    securities=[x for x in securities if x.get('ASSETCODE') in ASSETS]
    volumes=[]
    for x in securities:
        if date.fromisoformat(x['LASTTRADEDATE'])<=day+timedelta(days=2):continue
        rows=table(get('/history/engines/futures/markets/forts/securities/'+x['SECID']+'.json',{'from':str(day-timedelta(days=3)),'till':str(day-timedelta(days=1))}),'history')
        volumes.extend(dict(secid=r['SECID'],day=r['TRADEDATE'],volume=r.get('VOLUME') or 0) for r in rows)
    return dict(known_at=datetime.now(timezone.utc).isoformat(),for_day=str(day),securities=securities,volumes=volumes,policy=POLICY_VERSION,source=base)

def choose(snapshot,asset,day):
    valid={x['SECID']:x for x in snapshot.get('securities',[]) if x.get('ASSETCODE')==asset and date.fromisoformat(x['LASTTRADEDATE'])>day+timedelta(days=2)}
    volume={k:0. for k in valid}
    for row in snapshot.get('volumes',[]):
        d=date.fromisoformat(row['day']);k=row['secid']
        if k in valid and day-timedelta(days=3)<=d<day:volume[k]+=max(0.,float(row['volume']))
    ranked=sorted(valid,key=lambda k:(-volume[k],valid[k]['LASTTRADEDATE'],k))
    return ranked[0]+'@RTSX' if ranked and volume[ranked[0]]>0 else None

def transition(snapshot,asset,current,states,rules,day,minute):
    """Returns symbol + reason; never switches a held or pending instrument."""
    relevant=[states.get(r.key,{}) for r in rules if r.asset==asset]
    if any(x.get('position') for x in relevant):return current,'held_contract_pinned'
    if any(x.get('pending') for x in relevant):return current,'pending_contract_pinned'
    if minute>=420:return current,'roll_window_closed'
    target=choose(snapshot,asset,day)
    return (target,'prior_volume_roll' if target!=current else 'same_contract') if target else (current,'no_eligible_volume')

def entry_permitted(snapshot,asset,symbol,now):
    if not snapshot:return False
    age=(now-datetime.fromisoformat(snapshot['known_at'])).total_seconds()
    if age<0 or age>36*3600:return False
    day=now.astimezone(__import__('zoneinfo').ZoneInfo('Europe/Moscow')).date()
    rows=[x for x in snapshot.get('securities',[]) if x.get('ASSETCODE')==asset and x['SECID']==symbol.split('@')[0]]
    return bool(rows) and date.fromisoformat(rows[0]['LASTTRADEDATE'])>day+timedelta(days=2)
