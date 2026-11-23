"""Улучшает ли прогноз интенсивности утреннюю стратегию.

Направление процесс Хоукса не даёт - это измерено. Но он хорошо предсказывает
ВЕЛИЧИНУ будущего хода: средний |ход| растёт с 0.388% в тихом состоянии
до 0.619% в кластере, то есть на 60%.

Издержки при этом фиксированы (0.085% у какао). Значит в тихом состоянии
отношение преимущества к издержкам хуже, и такие дни выгоднее пропускать.
Направление для этого знать не нужно - его даёт наш утренний сигнал.

Считаем интенсивность на 11:00 по утренним барам и проверяем, разделяет ли
она дни на "стоит торговать" и "лучше пропустить".

ВАЖНО: фильтр отбирает часть дней, поэтому сделок станет меньше. Если средняя
сделка выросла, но общий итог упал - это ухудшение, а не улучшение.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "cache"
COST = {"COCOA": 0.085, "COFFEE": 0.128}
LOOKBACK, ENTRY_Z = 60, 1.0
K_EVENT = 2.0


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def build(asset: str) -> pd.DataFrame:
    b = pd.read_parquet(CACHE / f"{asset}_m1_front.parquet").set_index("begin")
    m5 = pd.DataFrame({"px": b["close"].resample("5min").last(),
                       "vol": b["volume"].resample("5min").sum()}).dropna().reset_index()
    m5 = m5.rename(columns={"begin": "ts"})
    m5["d"] = m5["ts"].dt.date
    m5["min"] = m5["ts"].dt.hour * 60 + m5["ts"].dt.minute
    m5["ret"] = m5["px"].pct_change() * 100
    m5["sd"] = m5["ret"].shift(1).rolling(500, min_periods=100).std()
    m5["event"] = (m5["ret"].abs() > K_EVENT * m5["sd"]).astype(float)

    morning = m5[(m5["min"] >= 7 * 60) & (m5["min"] <= 11 * 60)]
    g = morning.groupby("d")
    day = pd.DataFrame({
        "p_open": g["px"].first(), "p_11": g["px"].last(),
        "events": g["event"].sum(), "mvol": g["vol"].sum(),
        "range": (g["px"].max() / g["px"].min() - 1) * 100,
    })
    day["p_close"] = m5.groupby("d")["px"].last()
    day = day.dropna()

    day["drift"] = (day["p_11"] / day["p_open"] - 1) * 100
    day["fwd"] = (day["p_close"] / day["p_11"] - 1) * 100
    past = day["drift"].shift(1)
    z = (day["drift"] - past.rolling(LOOKBACK, min_periods=20).mean()) \
        / past.rolling(LOOKBACK, min_periods=20).std()
    day["z"] = z
    day["side"] = np.where(z > ENTRY_Z, -1, np.where(z < -ENTRY_Z, 1, 0))
    return day.dropna(subset=["z"])


def report(d: pd.DataFrame, cost: float, col: str, name: str) -> None:
    tr = d[d["side"] != 0].copy()
    tr["pnl"] = tr["side"] * tr["fwd"] - cost
    if len(tr) < 30:
        return
    print(f"\nФильтр по «{name}» (порог — медиана по прошлым дням):")
    thr = tr[col].shift(1).expanding(20).median()
    hi, lo = tr[tr[col] > thr], tr[tr[col] <= thr]

    print(f"{'группа':>22} {'сделок':>8} {'сред |ход|':>12} {'средняя':>10} "
          f"{'сумма':>9} {'Sharpe':>8}")
    print("-" * 74)
    for lbl, s in (("ВСЕ (без фильтра)", tr), (f"выше медианы", hi),
                   (f"ниже медианы", lo)):
        if len(s) < 15:
            continue
        sh = s["pnl"].mean() / s["pnl"].std() * np.sqrt(252 * len(s) / len(tr)) \
            if s["pnl"].std() > 0 else np.nan
        print(f"{lbl:>22} {len(s):>8} {s['fwd'].abs().mean():>11.3f}% "
              f"{s['pnl'].mean():>+9.3f}% {s['pnl'].sum():>+8.1f}% {sh:>8.2f}")


if __name__ == "__main__":
    for asset in ("COCOA", "COFFEE"):
        f = CACHE / f"{asset}_m1_front.parquet"
        if not f.exists():
            continue
        d = build(asset)
        cost = COST[asset]
        hr(f"{asset}: {len(d)} дней, сделок при пороге z>{ENTRY_Z}: "
           f"{int((d['side'] != 0).sum())}")

        tr = d[d["side"] != 0]
        for col, name in (("events", "число событий за утро"),
                          ("range", "размах утренних цен"),
                          ("mvol", "утренний объём")):
            c = tr[col].corr(tr["fwd"].abs())
            t = c * np.sqrt((len(tr) - 2) / max(1e-12, 1 - c**2))
            print(f"  corr({name}, |ход после 11:00|) = {c:+.3f}  t={t:+.2f}")

        for col, name in (("events", "число событий за утро"),
                          ("range", "размах утренних цен")):
            report(d, cost, col, name)
