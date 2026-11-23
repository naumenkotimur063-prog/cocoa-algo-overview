"""Проверка устойчивости: настоящая закономерность или подгонка под историю?

Логика проверки простая. Настоящая закономерность работает в широком диапазоне
разумных настроек - меняешь порог входа с 1.0 на 1.2, и результат меняется
плавно и остаётся положительным. Подгонка работает ровно в одной точке, а
рядом с ней разваливается.

Перебираем четыре независимых измерения:
  порог входа        насколько сильным должен быть сигнал
  окно нормировки    по скольким прошлым дням считаем норму
  время выхода       14:00, 18:00 или закрытие сессии
  состав сигнала     только базис, только дрейф, или оба

Если положительный результат держится на большинстве комбинаций - сигналу
можно верить. Если он живёт в одной клетке таблицы - это подгонка.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"

COST_RT = 4.32
CONTRACTS = 8
CAPITAL = 88_471.0


def zscore_past(s: pd.Series, win: int) -> pd.Series:
    past = s.shift(1)
    return (s - past.rolling(win, min_periods=20).mean()) / past.rolling(
        win, min_periods=20).std()


def evaluate(df: pd.DataFrame, entry_z: float, lookback: int,
             exit_col: str, mode: str) -> dict:
    d = df.copy()
    z_dev = zscore_past(d["dev"], lookback)
    z_drift = zscore_past(d["morning_drift"], lookback)

    if mode == "базис":
        sig = -z_dev
    elif mode == "дрейф":
        sig = -z_drift
    else:
        sig = -(z_dev + z_drift) / 2

    pos = np.where(sig > entry_z, 1, np.where(sig < -entry_z, -1, 0))
    move = (d[exit_col] - d["p_ice_open"]) * 10.0
    pnl = pd.Series(pos * move * CONTRACTS - np.abs(pos) * COST_RT * CONTRACTS,
                    index=d.index).dropna()

    trades = int((pos != 0).sum())
    if trades < 20:
        return {"trades": trades, "total": np.nan, "sharpe": np.nan, "dd": np.nan}

    eq = pnl.cumsum()
    return {
        "trades": trades,
        "total": pnl.sum(),
        "sharpe": pnl.mean() / pnl.std() * np.sqrt(252) if pnl.std() > 0 else 0.0,
        "dd": (eq.cummax() - eq).max(),
    }


if __name__ == "__main__":
    df = pd.read_parquet(PROC / "intraday_basis.parquet")
    print(f"Данные: {len(df)} дней, {df['date'].min():%Y-%m-%d} .. "
          f"{df['date'].max():%Y-%m-%d}")
    print(f"Базовая настройка из бэктеста: порог 1.0, окно 60, выход на закрытии, "
          f"оба сигнала\n")

    exits = {"14:00": "p_14", "18:00": "p_18", "закрытие": "p_close"}
    zs = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    lbs = [20, 40, 60, 90, 120]
    modes = ["базис", "дрейф", "оба"]

    print("=" * 78)
    print("1. ПОРОГ ВХОДА x ОКНО НОРМИРОВКИ (выход на закрытии, оба сигнала)")
    print("=" * 78)
    print(f"{'порог':>7} " + "".join(f"{f'окно {lb}':>13}" for lb in lbs))
    print("-" * 78)
    for z in zs:
        cells = []
        for lb in lbs:
            r = evaluate(df, z, lb, "p_close", "оба")
            cells.append("мало сделок" if np.isnan(r["total"])
                         else f"{r['total']:+8,.0f}({r['sharpe']:.1f})")
        print(f"{z:>7} " + "".join(f"{c:>13}" for c in cells))
    print("\n  в скобках - Sharpe")

    print("\n" + "=" * 78)
    print("2. ВРЕМЯ ВЫХОДА x СОСТАВ СИГНАЛА (порог 1.0, окно 60)")
    print("=" * 78)
    print(f"{'выход':>12} " + "".join(f"{m:>20}" for m in modes))
    print("-" * 78)
    for label, col in exits.items():
        cells = []
        for m in modes:
            r = evaluate(df, 1.0, 60, col, m)
            cells.append("мало" if np.isnan(r["total"])
                         else f"{r['total']:+8,.0f} (Sh {r['sharpe']:.2f})")
        print(f"{label:>12} " + "".join(f"{c:>20}" for c in cells))

    print("\n" + "=" * 78)
    print("3. СВОДКА ПО ВСЕМ КОМБИНАЦИЯМ")
    print("=" * 78)
    rows = []
    for z, lb, (lbl, col), m in itertools.product(zs, lbs, exits.items(), modes):
        r = evaluate(df, z, lb, col, m)
        if not np.isnan(r["total"]):
            rows.append({**r, "порог": z, "окно": lb, "выход": lbl, "сигнал": m})
    res = pd.DataFrame(rows)

    pos = (res["total"] > 0).mean() * 100
    print(f"Всего рабочих комбинаций:      {len(res)}")
    print(f"Прибыльных:                    {(res['total'] > 0).sum()} "
          f"({pos:.0f}%)")
    print(f"С Sharpe выше 1.0:             {(res['sharpe'] > 1).sum()} "
          f"({(res['sharpe'] > 1).mean() * 100:.0f}%)")
    print(f"\nМедианный результат:           {res['total'].median():+,.0f} руб")
    print(f"Медианный Sharpe:              {res['sharpe'].median():.2f}")
    print(f"Худшая комбинация:             {res['total'].min():+,.0f} руб")
    print(f"Лучшая комбинация:             {res['total'].max():+,.0f} руб")

    print("\nСамые слабые пять настроек:")
    for _, r in res.nsmallest(5, "total").iterrows():
        print(f"    порог {r['порог']}, окно {r['окно']:>3}, выход {r['выход']:>8}, "
              f"{r['сигнал']:>5}: {r['total']:+9,.0f} руб (Sh {r['sharpe']:.2f})")

    print("\nВЕРДИКТ:")
    if pos > 85 and res["sharpe"].median() > 0.8:
        print("  Сигнал устойчив: работает почти на всех разумных настройках.")
    elif pos > 65:
        print("  Сигнал скорее устойчив, но есть зоны, где он не работает.")
    else:
        print("  ПОХОЖЕ НА ПОДГОНКУ: результат держится лишь на части настроек.")
