"""Почему какао на 10-минутках убыточно, а на минутках прибыльно.

Два измерения одного инструмента разошлись в знаке. Пока не пойму причину,
доверять нельзя ни кросс-инструментальному тесту, ни выводу про кофе.

Две подозреваемые причины:
  1. РАЗНОЕ ОКНО ДАТ. Основной бэктест идёт с октября 2024, а сравнение пары
     какао-кофе - только с мая 2025, где есть данные по кофе.
  2. РАЗНАЯ ТОЧКА "11:00". На 10-минутках бар с началом 11:00 закрывается
     в 11:09, то есть в сигнал попадают 9 минут ПОСЛЕ открытия ICE.
     На минутках бар закрывается в 11:00:59. Это разные величины.

Разделяем эти два эффекта.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, CACHE = ROOT / "data" / "processed", ROOT / "data" / "cache"

LOOKBACK, ENTRY_Z, COST_PCT = 60, 1.0, 0.08
COMMON_START = pd.Timestamp("2025-05-20")


def strat_from_daily(d: pd.DataFrame) -> pd.Series:
    """Одинаковое правило для обоих источников данных."""
    past = d["drift"].shift(1)
    z = (d["drift"] - past.rolling(LOOKBACK, min_periods=20).mean()) \
        / past.rolling(LOOKBACK, min_periods=20).std()
    side = np.where(z > ENTRY_Z, -1, np.where(z < -ENTRY_Z, 1, 0))
    return pd.Series(side * d["fwd"] - np.abs(side) * COST_PCT, index=d.index)


def sharpe(x: pd.Series) -> float:
    return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan


def show(name: str, s: pd.Series) -> None:
    s = s.dropna()
    print(f"{name:>44} {len(s):>7} {(s != 0).sum():>8} {s.sum():>9.1f}% "
          f"{sharpe(s):>8.2f}")


if __name__ == "__main__":
    # --- источник А: минутки, тот же файл, что кормит основной бэктест ---
    m1 = pd.read_parquet(PROC / "intraday_basis.parquet")
    a = pd.DataFrame({
        "drift": m1["morning_drift"].values,
        "fwd": ((m1["p_close"] / m1["p_ice_open"] - 1) * 100).values,
    }, index=pd.to_datetime(m1["date"]).values)

    # --- источник Б: 10-минутки из кэша кросс-инструментального теста ---
    bars = pd.read_parquet(CACHE / "COCOA_m10.parquet")
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    gm = bars[mins <= 11 * 60].groupby("date")
    gd = bars.groupby("date")
    b = pd.DataFrame({
        "p_open": gm["close"].first(), "p_11": gm["close"].last(),
        "p_close": gd["close"].last(),
    }).dropna()
    b["drift"] = (b["p_11"] / b["p_open"] - 1) * 100
    b["fwd"] = (b["p_close"] / b["p_11"] - 1) * 100

    # --- источник В: 10-минутки, но точка 11:00 как на минутках (бар до 10:50) ---
    gm2 = bars[mins <= 11 * 60 - 10].groupby("date")
    c = pd.DataFrame({
        "p_open": gm2["close"].first(), "p_11": gm2["close"].last(),
        "p_close": gd["close"].last(),
    }).dropna()
    c["drift"] = (c["p_11"] / c["p_open"] - 1) * 100
    c["fwd"] = (c["p_close"] / c["p_11"] - 1) * 100

    print(f"{'вариант':>44} {'дней':>7} {'сделок':>8} {'сумма':>10} {'Sharpe':>8}")
    print("-" * 82)
    print("\nВСЯ ДОСТУПНАЯ ИСТОРИЯ:")
    show("минутки, точка 11:00", strat_from_daily(a))
    show("10-мин, точка 11:09 (как в тесте)", strat_from_daily(b))
    show("10-мин, точка 10:50", strat_from_daily(c))

    print("\nТОЛЬКО ОБЩЕЕ ОКНО С КОФЕ (с 2025-05-20):")
    show("минутки, точка 11:00", strat_from_daily(a)[a.index >= COMMON_START])
    show("10-мин, точка 11:09 (как в тесте)", strat_from_daily(b)[b.index >= COMMON_START])
    show("10-мин, точка 10:50", strat_from_daily(c)[c.index >= COMMON_START])

    print("\nСверка самих величин дрейфа между источниками:")
    j = a.join(b[["drift", "fwd"]], how="inner", rsuffix="_m10")
    print(f"  общих дней:                {len(j)}")
    print(f"  корреляция дрейфов:        {j['drift'].corr(j['drift_m10']):+.3f}")
    print(f"  среднее |расхождение|:     "
          f"{(j['drift'] - j['drift_m10']).abs().mean():.3f} п.п.")
    print(f"  ст.откл дрейфа: минутки {j['drift'].std():.2f}%, "
          f"10-мин {j['drift_m10'].std():.2f}%")
