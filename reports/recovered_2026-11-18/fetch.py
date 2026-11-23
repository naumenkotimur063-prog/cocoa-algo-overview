"""Download only historical bars; never writes observer state or orders."""
from pathlib import Path
import sys,json,time
from datetime import date,timedelta,datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.finam import FinamClient
OUT=Path(__file__).resolve().parent/'raw'
client=FinamClient(allow_trading=False)
errors=[]
for symbol in ['CCX6','CCG7','KCX6','KCG7','OJF7','OJH7']:
    for offset in range(10):
        day=date(2026,11,8)+timedelta(days=offset)
        p=OUT/f'{symbol}_{day}.json'
        if p.exists():continue
        for attempt in range(3):
            try:
                j=client.bars(symbol+'@RTSX','TIME_FRAME_M1',f'{day-timedelta(days=1)}T21:00:00Z',f'{day}T21:00:00Z')
                bars=j.get('bars',[])
                if len(bars)>=1400:raise ValueError('possible truncation')
                p.write_text(json.dumps(dict(symbol=symbol,day=str(day),retrieved_at=datetime.now(timezone.utc).isoformat(),bars=bars)),encoding='utf8')
                break
            except Exception as exc:
                if attempt==2:errors.append(dict(symbol=symbol,day=str(day),error_type=type(exc).__name__))
                time.sleep(1)
        time.sleep(.2)
    print(symbol,'downloaded',flush=True)
(OUT/'fetch_status.json').write_text(json.dumps(dict(errors=errors)),encoding='utf8')
print('errors',len(errors),flush=True)
