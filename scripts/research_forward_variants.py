"""Dedicated read-only observer. All positions and orders here are paper records."""
from pathlib import Path
import sys,json,time,os
from datetime import datetime,timezone
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.finam import FinamClient
from src.storage import FileLock,atomic_json,atomic_parquet
from src.research_variants import RULES,registry_hash
from src.research_forward import advance
from src.research_contracts import fetch_snapshot,transition,entry_permitted,POLICY_VERSION
from src.research_news import fetch_calendar,SCOPE as NEWS_SCOPE

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/research_variants/forward'
SYMBOLS={'COCOA':'CCX6@RTSX','COFFEE':'KCX6@RTSX','ORANGE':'OJF7@RTSX'}

def number(x):return float(x.get('value',0)) if isinstance(x,dict) else float(x or 0)

def append(path,value):
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

def main(once=False):
    OUT.mkdir(parents=True,exist_ok=True)
    with FileLock(OUT/'observer.lock',blocking=False):
        path=OUT/'state.json'
        state=json.loads(path.read_text(encoding='utf8')) if path.exists() else dict(started_at=datetime.now(timezone.utc).isoformat(),registry_hash=registry_hash(),rules={},polls=0)
        if state['registry_hash']!=registry_hash():raise ValueError('Changed registry: create a new forward version')
        client=FinamClient(allow_trading=False)
        # No account/order API is exposed to the state machine.
        warm={a:pd.read_parquet(OUT/f'{a}_warmup.parquet') for a in SYMBOLS};current={};lastbars=0
        mid={a:pd.read_parquet(OUT/f'{a}_mid_bars.parquet') if (OUT/f'{a}_mid_bars.parquet').exists() else pd.DataFrame(columns=['secid','begin','open','high','low','close','volume']) for a in SYMBOLS}
        state.setdefault('symbols',dict(SYMBOLS));contract_attempt=0
        cp=OUT/'contracts_latest.json';contract_snapshot=json.loads(cp.read_text(encoding='utf8')) if cp.exists() else None
        npth=OUT/'news_latest.json';news_calendar=json.loads(npth.read_text(encoding='utf8')) if npth.exists() else None;news_attempt=0
        if state.get('news_scope')!=NEWS_SCOPE:
            state['news_scope']=NEWS_SCOPE;state['news_scope_started_at']=datetime.now(timezone.utc).isoformat()
        # Migration pins pre-existing paper positions to the formerly fixed symbol.
        for r in RULES:
            pos=state['rules'].get(r.key,{}).get('position')
            if pos:pos.setdefault('symbol',state['symbols'][r.asset])
        atomic_json(path,state)
        while True:
            now=pd.Timestamp.now(tz='UTC');local=now.tz_convert('Europe/Moscow');day=local.date();errors=[]
            if (contract_snapshot is None or contract_snapshot.get('for_day')!=str(day)) and time.time()-contract_attempt>3600:
                contract_attempt=time.time()
                try:
                    contract_snapshot=fetch_snapshot(day);atomic_json(cp,contract_snapshot)
                    atomic_json(OUT/f'contracts_{day}.json',contract_snapshot)
                except Exception as exc:errors.append(dict(asset='contract_metadata',error_type=type(exc).__name__))
            if (news_calendar is None or news_calendar.get('for_day')!=str(day)) and time.time()-news_attempt>3600:
                news_attempt=time.time()
                try:
                    news_calendar=fetch_calendar();atomic_json(npth,news_calendar);atomic_json(OUT/f'news_{day}.json',news_calendar)
                except Exception as exc:errors.append(dict(asset='USDA_calendar',error_type=type(exc).__name__))
            for asset in SYMBOLS:
                symbol=state['symbols'][asset]
                if contract_snapshot and contract_snapshot.get('for_day')==str(day):
                    selected,reason=transition(contract_snapshot,asset,symbol,state['rules'],RULES,day,local.hour*60+local.minute)
                    if selected!=symbol:
                        if asset in current and current[asset].begin.max().date()<day:
                            warm[asset]=pd.concat([warm[asset],current[asset]],ignore_index=True).drop_duplicates(['begin','secid']).sort_values('begin')
                            warm[asset]=warm[asset][warm[asset].begin>=pd.Timestamp(day)-pd.Timedelta(days=150)]
                            atomic_parquet(OUT/f'{asset}_warmup.parquet',warm[asset])
                        append(OUT/'contract_events.jsonl',dict(known_at=now.isoformat(),asset=asset,old=symbol,new=selected,reason=reason,policy=POLICY_VERSION))
                        state['symbols'][asset]=selected;symbol=selected;current.pop(asset,None)
                        atomic_json(path,state)
                try:
                    qraw=client.last_quote(symbol);braw=client.orderbook(symbol);received=pd.Timestamp.now(tz='UTC')
                    q0=qraw.get('quote',qraw);q=dict(timestamp=q0['timestamp'],bid=number(q0.get('bid')),ask=number(q0.get('ask')),last=number(q0.get('last')),symbol=symbol)
                    rows=braw.get('orderbook',braw).get('rows',[]);book=dict(bids=[],asks=[])
                    for row in rows:
                        p=number(row['price']);buy=number(row.get('buy_size'));sell=number(row.get('sell_size'))
                        if buy>0:book['bids'].append([p,buy])
                        if sell>0:book['asks'].append([p,sell])
                    append(OUT/f'snapshots_{day}.jsonl',dict(asset=asset,symbol=symbol,known_at=received.isoformat(),request_started_at=now.isoformat(),quote=q,book=book,registry_hash=registry_hash()))
                    # Mid bars use receipt time, not a backdated source timestamp.
                    # Volume counts observations here, not traded contracts.
                    age=(received-pd.Timestamp(q['timestamp'])).total_seconds()
                    if 0<=age<=60 and 0<q['bid']<q['ask']:
                        bucket=received.tz_convert('Europe/Moscow').tz_localize(None).floor('min');price=(q['bid']+q['ask'])/2
                        frame=mid[asset]
                        if len(frame) and frame.iloc[-1].begin==bucket and frame.iloc[-1].secid==symbol.split('@')[0]:
                            i=frame.index[-1];frame.loc[i,'high']=max(frame.loc[i,'high'],price);frame.loc[i,'low']=min(frame.loc[i,'low'],price);frame.loc[i,'close']=price;frame.loc[i,'volume']+=1
                        else:
                            frame=pd.concat([frame,pd.DataFrame([dict(secid=symbol.split('@')[0],begin=bucket,open=price,high=price,low=price,close=price,volume=1.)])],ignore_index=True)
                        mid[asset]=frame[frame.begin>=bucket-pd.Timedelta(days=150)].reset_index(drop=True)
                        atomic_parquet(OUT/f'{asset}_mid_bars.parquet',mid[asset])
                    if asset in current and current[asset].begin.max().date()<day:
                        warm[asset]=pd.concat([warm[asset],current[asset]],ignore_index=True).drop_duplicates(['begin','secid']).sort_values('begin')
                        warm[asset]=warm[asset][warm[asset].begin>=pd.Timestamp(day)-pd.Timedelta(days=150)]
                        atomic_parquet(OUT/f'{asset}_warmup.parquet',warm[asset]);del current[asset]
                    if time.time()-lastbars>=60 or asset not in current:
                        start=local.normalize().tz_convert('UTC').isoformat().replace('+00:00','Z')
                        end=received.isoformat().replace('+00:00','Z')
                        raw=client.bars(symbol,'TIME_FRAME_M1',start,end).get('bars',[]);rs=[]
                        for x in raw:
                            t=pd.Timestamp(x['timestamp']).tz_convert('Europe/Moscow').tz_localize(None)
                            if t+pd.Timedelta(minutes=1)>received.tz_convert('Europe/Moscow').tz_localize(None):continue
                            rs.append(dict(secid=symbol.split('@')[0],begin=t,**{k:number(x[k]) for k in ['open','high','low','close','volume']}))
                        if rs:
                            current[asset]=pd.DataFrame(rs);atomic_parquet(OUT/f'{asset}_{day}_bars.parquet',current[asset])
                    if asset not in current or current[asset].begin.max().date()!=day:continue
                    today=current[asset].begin.min().normalize();bars=pd.concat([warm[asset][warm[asset].begin<today],current[asset]],ignore_index=True)
                    for r in RULES:
                        if r.asset!=asset:continue
                        st=state['rules'].setdefault(r.key,{})
                        if not st.get('position') and not entry_permitted(contract_snapshot,asset,symbol,received.to_pydatetime()):
                            st['pending']=None
                            if st.get('skip_reason')!='contract_metadata_or_expiry_block':
                                append(OUT/'events.jsonl',dict(known_at=received.isoformat(),key=r.key,kind='skip',reason='contract_metadata_or_expiry_block'))
                                st['skip_reason']='contract_metadata_or_expiry_block'
                            continue
                        feed=mid[asset][mid[asset].begin<received.tz_convert('Europe/Moscow').tz_localize(None).floor('min')] if r.quotes and r.kind!='quiet' else bars
                        effective_start=state['news_scope_started_at'] if r.news else state['started_at']
                        for event in advance(st,r,feed,q,book,received,effective_start,news_calendar=news_calendar):append(OUT/'events.jsonl',event)
                except Exception as exc:
                    # Avoid writing credentials or raw authenticated responses.
                    errors.append(dict(asset=asset,error_type=type(exc).__name__))
            if time.time()-lastbars>=60:lastbars=time.time()
            state['polls']+=1;state['last_poll_at']=pd.Timestamp.now(tz='UTC').isoformat();state['errors']=errors
            atomic_json(path,state)
            print(json.dumps(dict(poll=state['polls'],at=state['last_poll_at'],errors=errors)),flush=True)
            if once:return
            time.sleep(30)

if __name__=='__main__':main('--once' in sys.argv)
