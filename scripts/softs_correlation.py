"""Насколько независимы четыре подтверждения на товарах ICE.

Какао, кофе, сахар и сок торгует одна и та же российская розница в одни и те же
часы. Если их утренние движения синхронны, то четыре значимых результата - это
по сути ОДНО наблюдение, повторённое четыре раза, и счёт "4 из 4" переоценивает
силу доказательства.

Проверяем две вещи:
  1. корреляцию самих сигналов (утренних дрейфов) между инструментами,
  2. корреляцию результатов сделок - от неё зависит, даёт ли торговля
     нескольких инструментов реальную диверсификацию.

Бары кэшируются в data/cache, чтобы повторные запуски были мгновенными.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import iss  # noqa: E402

CACHE = ROOT / "data" / "cache"
PROC = ROOT / "data" / "processed"
MONTH_CODES = "FGHJKMNQUVXZ"
START, END = "2024-09-01", "2027-12-31"
ICE_OPEN_HOUR = 11

SOFTS = {"COCOA": "какао", "COFFEE": "кофе", "SUGR": "сахар", "ORANGE": "сок"}
LOOKBACK, ENTRY_Z = 60, 1.0


def bars_for(asset: str) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / f"{asset}_m10.parquet"
    if cached.exists():
        return pd.read_parquet(cached)

    live = iss.live_contracts(asset)
    prefix = live["SECID"].iloc[0][:-2]
    frames = []
    for y in "4567":
        for m in MONTH_CODES:
            secid = f"{prefix}{m}{y}"
            if iss.candles(secid, START, END, iss.D1).empty:
                continue
            df = iss.candles(secid, START, END, iss.M10)
            if not df.empty:
                frames.append(df)

    bars = pd.concat(frames, ignore_index=True)
    bars["date"] = bars["begin"].dt.normalize()
    daily = bars.groupby(["date", "secid"], as_index=False)["volume"].sum()
    front = daily.loc[daily.groupby("date")["volume"].idxmax(), ["date", "secid"]]
    bars = bars.merge(front, on=["date", "secid"]).sort_values("begin")
    bars.to_parquet(cached, index=False)
    return bars


def daily_series(bars: pd.DataFrame) -> pd.DataFrame:
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    gm = bars[mins <= ICE_OPEN_HOUR * 60].groupby("date")
    gd = bars.groupby("date")

    d = pd.DataFrame({
        "p_open": gm["close"].first(), "p_11": gm["close"].last(),
        "p_close": gd["close"].last(),
    }).dropna()
    d["drift"] = (d["p_11"] / d["p_open"] - 1) * 100
    d["fwd"] = (d["p_close"] / d["p_11"] - 1) * 100
    d = d[(d["drift"].abs() < 25) & (d["fwd"].abs() < 25)]

    past = d["drift"].shift(1)
    z = (d["drift"] - past.rolling(LOOKBACK, min_periods=20).mean()) \
        / past.rolling(LOOKBACK, min_periods=20).std()
    d["z"] = z
    d["side"] = np.where(z > ENTRY_Z, -1, np.where(z < -ENTRY_Z, 1, 0))
    # результат в процентах от номинала: издержки 0.08% (4.32 руб на 5400)
    d["ret_pct"] = d["side"] * d["fwd"] - np.abs(d["side"]) * 0.08
    return d.reset_index()


if __name__ == "__main__":
    series = {}
    for code, name in SOFTS.items():
        print(f"загружаю {code} ({name})...")
        series[code] = daily_series(bars_for(code))

    drift = pd.DataFrame({c: s.set_index("date")["drift"] for c, s in series.items()})
    pnl = pd.DataFrame({c: s.set_index("date")["ret_pct"] for c, s in series.items()})

    print(f"\n{'=' * 70}\n1. КОРРЕЛЯЦИЯ УТРЕННИХ ДРЕЙФОВ (сигналов)\n{'=' * 70}")
    print(drift.corr().round(3).to_string())
    off = drift.corr().where(~np.eye(len(SOFTS), dtype=bool)).stack()
    print(f"\nсредняя парная корреляция: {off.mean():.3f}")

    print(f"\n{'=' * 70}\n2. КОРРЕЛЯЦИЯ РЕЗУЛЬТАТОВ СДЕЛОК\n{'=' * 70}")
    print(pnl.corr().round(3).to_string())
    off2 = pnl.corr().where(~np.eye(len(SOFTS), dtype=bool)).stack()
    print(f"\nсредняя парная корреляция: {off2.mean():.3f}")

    print(f"\n{'=' * 70}\n3. СКОЛЬКО НЕЗАВИСИМЫХ ПОДТВЕРЖДЕНИЙ НА САМОМ ДЕЛЕ\n{'=' * 70}")
    r = max(off.mean(), 0.0)
    n = len(SOFTS)
    eff = n / (1 + (n - 1) * r)      # эффективный размер выборки при равной корреляции
    print(f"инструментов:                {n}")
    print(f"средняя корреляция сигналов: {r:.3f}")
    print(f"эффективно независимых:      {eff:.2f}")

    print(f"\n{'=' * 70}\n4. ДАЁТ ЛИ ПОРТФЕЛЬ ДИВЕРСИФИКАЦИЮ\n{'=' * 70}")
    print(f"{'актив':>8} {'сделок':>8} {'сред. сделка':>14} {'сумма, %':>10} {'Sharpe':>8}")
    print("-" * 56)
    for c, s in series.items():
        t = s[s["side"] != 0]["ret_pct"]
        sh = t.mean() / t.std() * np.sqrt(252) if len(t) > 5 and t.std() > 0 else np.nan
        print(f"{c:>8} {len(t):>8} {t.mean():>13.3f}% {t.sum():>9.1f}% {sh:>8.2f}")

    port = pnl.mean(axis=1).dropna()          # равные веса, дни без сделок = 0
    sh_p = port.mean() / port.std() * np.sqrt(252) if port.std() > 0 else np.nan
    singles = []
    for c, s in series.items():
        x = s.set_index("date")["ret_pct"].reindex(port.index).fillna(0)
        singles.append(x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else 0)
    print(f"\nSharpe портфеля из четырёх (равные веса): {sh_p:.2f}")
    print(f"Sharpe лучшего одиночного инструмента:    {max(singles):.2f}")
    print(f"Средний Sharpe одиночных:                 {np.mean(singles):.2f}")

    PROC.mkdir(parents=True, exist_ok=True)
    pnl.to_csv(PROC / "softs_pnl.csv", encoding="utf-8-sig")
