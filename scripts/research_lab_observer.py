"""Read shared observation files; no broker client and no credentials required."""
from pathlib import Path
import sys,json,time
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.research_lab_v2 import MODELS,digest
from src.research_lab_forward import SELECTED,advance
if '--v3' in sys.argv:
    from src.research_lab_v3 import MODELS,digest
    SELECTED=('cocoa_loweff','cocoa_liquid')
from src.storage import FileLock,atomic_json
ROOT=Path(__file__).resolve().parents[1]
FEED=Path('/opt/cocoa-research-variants/data/research_variants/forward')
OUT=ROOT/'data'
def latest(path):
    if not path.exists():return {}
    with path.open('rb') as f:
        f.seek(0,2);size=f.tell();f.seek(max(0,size-65536));lines=f.read().splitlines()
    out={}
    for line in lines:
        try:
            j=json.loads(line);out[j['asset']]=j
        except (ValueError,KeyError):continue
    return out
def main(once=False):
    OUT.mkdir(exist_ok=True)
    with FileLock(OUT/'observer.lock',blocking=False):
        path=OUT/'state.json'
        s=json.loads(path.read_text()) if path.exists() else dict(started_at=pd.Timestamp.now(tz='UTC').isoformat(),model_hash=digest(),selected=list(SELECTED),rules={},events=[],polls=0)
        assert s['model_hash']==digest() and s['selected']==list(SELECTED)
        while True:
            now=pd.Timestamp.now(tz='UTC');local=now.tz_convert('Europe/Moscow');day=str(local.date());errors=[]
            try:
                quotes=latest(FEED/f'snapshots_{day}.jsonl')
                meta=json.loads((FEED/'contracts_latest.json').read_text())
                for asset in sorted({m.asset for m in MODELS if m.key in SELECTED}):
                    snap=quotes.get(asset)
                    if not snap:
                        errors.append(asset+'_missing_feed');continue
                    q=snap['quote']
                    # A stale collector must not be mistaken for a current BBO.
                    if (now-pd.Timestamp(snap['known_at'])).total_seconds()>90:
                        errors.append(asset+'_stale_feed');continue
                    bars=None
                    if 660<=local.hour*60+local.minute<=670:
                        warm=pd.read_parquet(FEED/f'{asset}_warmup.parquet')
                        seed=ROOT/'seed'/f'{asset}.parquet'
                        if seed.exists():
                            initial=pd.read_parquet(seed)
                            warm=pd.concat([initial,warm[warm.begin>initial.begin.max()]],ignore_index=True)
                        warm=warm[warm.begin>=pd.Timestamp(day)-pd.Timedelta(days=150)]
                        cur=pd.read_parquet(FEED/f'{asset}_{day}_bars.parquet')
                        bars=pd.concat([warm[warm.begin<pd.Timestamp(day)],cur],ignore_index=True)
                    for model in MODELS:
                        if model.key not in SELECTED or model.asset!=asset:continue
                        state=s['rules'].setdefault(model.key,{})
                        s['events'].extend(advance(state,model,bars,q,now,s['started_at'],meta))
                s['feed_last_seen']={a:j['known_at'] for a,j in quotes.items()}
            except Exception as exc:errors.append(type(exc).__name__)
            s.update(last_poll_at=now.isoformat(),errors=errors,polls=s['polls']+1)
            # Events and positions form ONE atomic commit, avoiding duplicate exits after a crash.
            atomic_json(path,s)
            print(json.dumps(dict(at=s['last_poll_at'],errors=errors,polls=s['polls'])),flush=True)
            if once:return
            time.sleep(30)
if __name__=='__main__':main('--once' in sys.argv)
