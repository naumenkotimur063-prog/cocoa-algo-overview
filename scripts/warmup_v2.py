"""Build causal drift caches once per asset, without writing strategy journals."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src import strategy
from src.storage import atomic_parquet


if __name__=='__main__':
    for asset in ('COCOA','COFFEE'):
        print(f'{asset}: downloading causal historical bars',flush=True)
        bars=strategy.front_contract_bars(asset,days=150)
        if bars.empty:
            raise RuntimeError('No causal bars')
        for mode,cut in [('morning',660),('morning',630),('evening',660)]:
            if asset=='COFFEE' and cut==630:
                continue
            sfx=('' if mode=='morning' else '_eve')+('' if cut==660 else f'_c{cut}')
            cache=ROOT/'data'/f'drift_v2{sfx}_{asset.lower()}.parquet'
            drift=strategy.daily_drift(bars,mode,cut)
            if drift.drift_pct.notna().sum()<strategy.MIN_HISTORY:
                raise RuntimeError(f'{asset}/{mode}: insufficient history')
            atomic_parquet(cache,drift.tail(400))
            print(f'{cache.name}: {len(drift)} days, last={drift.date.max()}',flush=True)
