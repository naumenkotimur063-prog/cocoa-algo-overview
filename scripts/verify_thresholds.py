"""Offline comparison of current signal decisions and journal threshold reports.

Uses frozen local bars; this is a consistency check, not independent performance
validation. Cached front-only series cannot repair historical contract selection.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
from dawn_paper import CONTRACTS, THRESHOLDS, pnl_at
from src import strategy
from src.continuous import causal_front_bars


def history_bars(asset):
    prefix={'COCOA':'CC','COFFEE':'KC'}[asset]
    files=sorted((ROOT/'data/raw').glob(prefix+'*_m1.parquet'))
    if files:
        return causal_front_bars(pd.concat([pd.read_parquet(p) for p in files],ignore_index=True))
    for path in [ROOT/'data/cache'/f'{asset}_m1_front_ext.parquet',
                 ROOT/'data/cache'/f'{asset}_m1_front.parquet',
                 ROOT/'data/processed'/f'{asset.lower()}_m1.parquet']:
        if path.exists():
            print(f'{asset}: frozen front-only cache; historical contract selection is not validated')
            return pd.read_parquet(path)
    raise FileNotFoundError(f'No local minute bars for {asset}')


def journal_from_history(asset):
    bars=history_bars(asset)
    d=strategy.daily_drift(bars)
    m=bars.begin.dt.hour*60+bars.begin.dt.minute
    b=bars[m<23*60+45].copy()
    b['date']=b.begin.dt.normalize()
    close=b.groupby('date').close.last()
    d=d.merge(close.rename('price_close'),on='date',how='left')
    past=d.drift_pct.shift(1)
    z=(d.drift_pct-past.rolling(strategy.LOOKBACK,strategy.MIN_HISTORY).mean())/past.rolling(strategy.LOOKBACK,strategy.MIN_HISTORY).std()
    return pd.DataFrame({'date':d.date.astype(str),'asset':asset,'z':z,
                         'price_11':d.p_11,'price_close':d.price_close}).dropna(subset=['z'])


def main():
    mismatches=0
    for asset in strategy.TRADED:
        bars=history_bars(asset)
        journal=journal_from_history(asset)
        pnl=pnl_at(journal,asset,strategy.ENTRY_Z)
        checked=0
        for row in journal.tail(30).itertuples():
            signal=strategy.compute(asset,bars=bars,as_of=pd.Timestamp(row.date).date())
            report_side=-1 if row.z>strategy.ENTRY_Z else 1 if row.z < -strategy.ENTRY_Z else 0
            mismatches+=int(signal.side!=report_side or not np.isclose(signal.z,row.z))
            checked+=1
        print(f'{asset}: checked {checked} current signals; closed nonzero PnL rows={int(pnl.ne(0).sum())}')
    print(f'Mismatches={mismatches}; no network or trading requests')
    raise SystemExit(bool(mismatches))


if __name__=='__main__':
    main()
