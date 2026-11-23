"""Recalculate recorded slots with bounded exits into a NEW, hypothetical archive.

Uses contracts recorded at the time, not future daily volume. Never edits source
journals or requests orders. All results are reconstructed, including shadow slots.
"""
from __future__ import annotations
import argparse
import importlib.util
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.finam import FinamClient
from src.marketdata import finam_candles
from src.session_clock import leader_closed, CalendarUnavailable
from src.storage import atomic_text


class ReadClient(FinamClient):
    def __init__(self):
        super().__init__(allow_trading=False)

    def bars(self,*args,**kwargs):
        time.sleep(1)  # leave API headroom for scheduled strategies
        return super().bars(*args,**kwargs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--morning',action='store_true')
    parser.add_argument('--until',default=str(date.today()-timedelta(days=1)))
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    spec=importlib.util.spec_from_file_location('dusk_rebuild',ROOT/'scripts/dusk_live.py')
    dusk=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dusk)
    dusk.MORNING=args.morning
    source=ROOT/'data'/('dusk_morning_journal.csv' if args.morning else 'dusk_journal.csv')
    original=pd.read_csv(source)
    output=Path(args.output).resolve()
    if output==source.resolve() or output.exists():
        parser.error('Output must be a new file, not an existing archive or source journal')
    original=original[original.day<=args.until].copy()
    cache=output.parent/'rebuild_bars'
    cache.mkdir(parents=True,exist_ok=True)
    client=ReadClient()
    results=[]
    skipped=[]
    for asset,g in original.groupby('asset'):
        for symbol,part in g.groupby('symbol'):
            secid=symbol.split('@')[0]
            path=cache/f'{secid}_{part.day.min()}_{part.day.max()}.parquet'
            print(f'{asset} {secid}: {part.day.min()}..{part.day.max()}',flush=True)
            if path.exists():
                bars=pd.read_parquet(path)
            else:
                bars=finam_candles(secid,part.day.min(),part.day.max(),1,client=client)
                bars.to_parquet(path,index=False)
            for day,slots in part.groupby('day'):
                d=date.fromisoformat(day)
                minutes=[int(s[11:13])*60+int(s[14:16]) for s in slots.slot_at.astype(str)]
                try:
                    rows=dusk.reconstruct(asset,bars,d,set(),datetime.now(),args.morning and leader_closed(d),minutes)
                except CalendarUnavailable as e:
                    skipped.append({'day':day,'asset':asset,'reason':str(e)})
                    continue
                recorded=set(slots.slot_at.astype(str).str[:16])
                for row in rows:
                    if row['slot_at'][:16] in recorded:
                        row['rules_version']=dusk.RULES_VERSION
                        row['note']+='; recalculated separately; recorded contract and slot'
                        results.append(row)
            print(f'Completed {asset} {secid}, output slots so far {len(results)}',flush=True)
    result=pd.DataFrame(results).reindex(columns=dusk.COLUMNS)
    if result.empty:
        raise RuntimeError('No reconstructed slots; original journals were not changed')
    result=result.sort_values(['day','asset','slot_at'])
    atomic_text(output,result.to_csv(index=False))
    pd.DataFrame(skipped,columns=['day','asset','reason']).to_csv(output.with_suffix('.skipped.csv'),index=False)
    trades=result[result.side.ne(0)&result.pnl_rub.notna()]
    print(trades.groupby('asset').agg(trades=('pnl_rub','size'),rub_all_overlapping=('pnl_rub','sum'),
                                     mean_pct=('pnl_pct','mean')).to_string(),flush=True)
    print(f'NEW ARCHIVE {output}; source journal unchanged; not an independent forward test',flush=True)


if __name__=='__main__':
    main()
