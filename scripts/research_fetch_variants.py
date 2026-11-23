"""Read-only, resumable contract bar download. Run on the observation VPS."""
import sys, time, json
from pathlib import Path
from datetime import date, timedelta
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.finam import FinamClient

def main():
    out = Path('data/research_variants/raw'); out.mkdir(parents=True, exist_ok=True)
    client = FinamClient(allow_trading=False)
    symbols = ['CCQ6', 'CCX6', 'CCG7', 'KCX6', 'KCG7', 'OJX6', 'OJF7']
    start, end = date(2026, 9, 10), date(2026, 11, 4)
    errors = []
    for symbol in symbols:
        day = start
        while day <= end:
            target = out / f'{symbol}_{day}.json'
            if not target.exists():
                try:
                    # One UTC interval covers precisely one Moscow calendar day.
                    a = f'{day-timedelta(days=1)}T21:00:00Z'
                    b = f'{day}T21:00:00Z'
                    result = client.bars(symbol+'@RTSX', 'TIME_FRAME_M1', a, b)
                    bars = result.get('bars', [])
                    if len(bars) >= 1400:
                        raise ValueError('possible truncation: verify pagination')
                    tmp = target.with_suffix('.tmp')
                    tmp.write_text(json.dumps({'symbol':symbol,'day':str(day),'bars':bars}), encoding='utf8')
                    tmp.replace(target)
                except Exception as exc:
                    errors.append({'symbol':symbol,'day':str(day),'error_type':type(exc).__name__})
                time.sleep(.20)
            day += timedelta(days=1)
        print(symbol, 'complete', flush=True)
    (out.parent/'fetch_status.json').write_text(json.dumps({'errors':errors,'end':str(end)}), encoding='utf8')
    print('finished; errors',len(errors),flush=True)

if __name__ == '__main__': main()
