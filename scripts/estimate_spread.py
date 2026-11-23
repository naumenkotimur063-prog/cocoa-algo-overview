"""Шаг 2в: оценка реального спреда.

Стакан ISS анонимно не отдаёт, а спред - это издержка, которая БОЛЬШЕ комиссии.
Поэтому оцениваем его из минутных баров тремя независимыми способами.
Если оценки сойдутся - числу можно верить.

  Roll (1984)      : спред = 2*sqrt(-cov(r_t, r_t-1)); завышает, когда есть
                     настоящий возврат к среднему, а не только прыжок по спреду
  Corwin-Schultz   : из high/low двух соседних баров, устойчив к тренду
  Тихие минуты     : в минуте с 1-2 сделками high-low - это и есть спред

Все величины - в рублях на контракт (1 тик = 1 руб).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
COMMISSION_RT = 2.32


def roll_spread(df: pd.DataFrame) -> float:
    r = df["ret_rub"].dropna()
    cov = r.autocorr(1) * r.var()
    return 2 * np.sqrt(-cov) if cov < 0 else float("nan")


def corwin_schultz(df: pd.DataFrame) -> float:
    """Оценка по high/low пар соседних баров. Отрицательные оценки отбрасываем."""
    h, l = df["high"] * 10.0, df["low"] * 10.0
    h2 = pd.concat([h, h.shift(1)], axis=1).max(axis=1)
    l2 = pd.concat([l, l.shift(1)], axis=1).min(axis=1)

    ok = (l > 0) & (l.shift(1) > 0) & (l2 > 0) & (df["secid"] == df["secid"].shift(1))
    beta = (np.log(h / l) ** 2 + np.log(h.shift(1) / l.shift(1)) ** 2)[ok]
    gamma = (np.log(h2 / l2) ** 2)[ok]

    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    s = s[s > 0]
    mid = (df["close"] * 10.0)[ok].reindex(s.index)
    return float((s * mid).median())


def quiet_minutes(df: pd.DataFrame) -> None:
    """В минутах с минимальным числом сделок high-low ~ ширина спреда."""
    d = df[df["volume"] > 0].copy()
    d["hl_ticks"] = (d["high"] - d["low"]) * 10.0

    print(f"{'объём за минуту':>18} {'баров':>9} {'медиана H-L':>13} {'сред H-L':>10}")
    print("-" * 56)
    for lo, hi, label in [
        (1, 5, "1-5 контрактов"), (6, 20, "6-20"), (21, 100, "21-100"),
        (101, 500, "101-500"), (501, 10**9, "500+"),
    ]:
        sub = d[(d["volume"] >= lo) & (d["volume"] <= hi)]
        if sub.empty:
            continue
        print(f"{label:>18} {len(sub):>9,} {sub['hl_ticks'].median():>12.1f}₽ "
              f"{sub['hl_ticks'].mean():>9.1f}₽")

    tiny = d[d["volume"] <= 5]["hl_ticks"]
    print(f"\nВ самых тихих минутах (<=5 контрактов):")
    for p in (0.25, 0.5, 0.75, 0.9):
        print(f"    {int(p*100)}-й перцентиль H-L: {tiny.quantile(p):.1f}₽")


if __name__ == "__main__":
    df = pd.read_parquet(PROC / "cocoa_m1.parquet")

    print("=" * 72)
    print("ОЦЕНКА СПРЕДА (руб на контракт, 1 тик = 1 руб)")
    print("=" * 72)

    r = roll_spread(df)
    cs = corwin_schultz(df)
    print(f"\nRoll (1984):            {r:5.2f} руб   (верхняя граница, завышает)")
    print(f"Corwin-Schultz (2012):  {cs:5.2f} руб")

    print("\nШирина бара по группам активности:")
    quiet_minutes(df)

    print("\n" + "=" * 72)
    print("ИТОГОВАЯ МОДЕЛЬ ИЗДЕРЖЕК НА КРУГ, руб/контракт")
    print("=" * 72)
    print(f"  комиссия (Финам 0.45 + биржа 0.71, x2):     {COMMISSION_RT:5.2f}")
    print(f"  + переход через спред 2 раза (по 1 тику):   {2.0:5.2f}")
    print(f"  {'-' * 46}")
    print(f"  агрессивный вход и выход по рынку:          {COMMISSION_RT + 2.0:5.2f}")
    print(f"  пассивный вход, выход по рынку:             {COMMISSION_RT + 1.0:5.2f}")
    print(f"  пассивный вход и выход (лимитками):         {COMMISSION_RT:5.2f}")
