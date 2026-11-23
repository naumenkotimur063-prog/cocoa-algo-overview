"""Сверка боевого кода с исследовательским.

Бэктест считает дрейф из заранее скачанных parquet-файлов, а бот - из живых
запросов к ISS. Это два разных пути к одному числу. Если они расходятся,
форвард-тест будет измерять не ту стратегию, которую мы проверяли на истории,
и сравнивать результаты будет бессмысленно.

Сверяем дрейф по дням, за которые есть обе версии.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import strategy  # noqa: E402

PROC = ROOT / "data" / "processed"

if __name__ == "__main__":
    print("Считаю дрейф боевым кодом (живые запросы к ISS)...")
    live = strategy.daily_drift(strategy.front_contract_bars("COCOA", days=150))
    live["d"] = live["date"].dt.date

    print("Читаю дрейф исследовательского контура...")
    research = pd.read_parquet(PROC / "intraday_basis.parquet")[["date", "morning_drift"]]
    research["d"] = research["date"].dt.date

    both = live.merge(research, on="d", suffixes=("_live", "_res"))
    both["diff"] = (both["drift_pct"] - both["morning_drift"]).abs()

    print(f"\nСовпавших дней: {len(both)}")
    print(f"Максимальное расхождение: {both['diff'].max():.6f} п.п.")
    print(f"Среднее расхождение:      {both['diff'].mean():.6f} п.п.")

    bad = both[both["diff"] > 0.01]
    if bad.empty:
        print("\nРасхождений нет: боевой код воспроизводит исследовательский.")
    else:
        print(f"\nРАСХОЖДЕНИЯ на {len(bad)} днях - разбираться до запуска:")
        print(bad[["d", "drift_pct", "morning_drift", "diff"]].head(15).to_string(index=False))

    # заодно проверяем, что совпадают и решения, а не только числа
    print("\nСверка решений за последние 30 общих дней:")
    tail = both.tail(30).copy()
    hist = live.set_index("d")["drift_pct"]
    agree = 0
    for _, r in tail.iterrows():
        past = hist[hist.index < r["d"]].tail(strategy.LOOKBACK)
        if len(past) < strategy.MIN_HISTORY:
            continue
        z_live = (r["drift_pct"] - past.mean()) / past.std()
        z_res = (r["morning_drift"] - past.mean()) / past.std()
        side_live = 1 if z_live < -strategy.ENTRY_Z else (-1 if z_live > strategy.ENTRY_Z else 0)
        side_res = 1 if z_res < -strategy.ENTRY_Z else (-1 if z_res > strategy.ENTRY_Z else 0)
        agree += side_live == side_res
    print(f"  решения совпали в {agree} случаях из {len(tail)}")
