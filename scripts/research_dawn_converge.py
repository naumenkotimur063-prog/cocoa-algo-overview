"""РАССВЕТ: выход в момент схождения с Нью-Йорком (17.09.2026).

Идея пользователя: не держать позицию до вечера, а закрыть, когда цена на
Мосбирже вернётся к справедливой, которую задаёт ICE.

  справедливая цена  = ICE (USD/т) x USDRUB (Si)
  базис              = ln(Мосбиржа) - ln(справедливая), в процентах
  норма базиса       = базис на закрытии ICE накануне (последний общий бар)
  схождение          = после открытия ICE базис вернулся к норме:
                       лонг - базис поднялся до нормы, шорт - опустился

Уровень базиса не ноль и медленно ползёт (разные контракты, сроки, пересчёт
единиц), поэтому сравниваем с нормой вчерашнего вечера, а не с нулём.

Выходы, вход во всех - по правилу РАССВЕТА в 11:00 (порог 0.75):
  A  закрытие сессии
  B  закрытие ICE
  C  схождение, а если его не было - закрытие ICE
  D  схождение, а если его не было - закрытие сессии
  E  первый бар ICE (11:50) - что даёт само открытие Нью-Йорка
  F  схождение наполовину, иначе закрытие ICE

ICE-бар с отметкой t описывает интервал [t, t+5 мин) и известен только в t+5.
Курс Si берётся последний известный.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import strategy  # noqa: E402
from src.specs import SPECS  # noqa: E402

CACHE = ROOT / "data" / "cache"
THR = 0.75


def load():
    b = pd.read_parquet(CACHE / "COCOA_m1_front.parquet").sort_values("begin").reset_index(drop=True)
    ice = pd.read_parquet(CACHE / "ice_cc_m5_180d.parquet").sort_values("ts")
    ice["known_at"] = ice["ts"] + pd.Timedelta(minutes=5)
    si = pd.read_parquet(CACHE / "Si_m10.parquet").sort_values("begin")
    si["known_at"] = si["begin"] + pd.Timedelta(minutes=10)
    si["usd"] = si["close"] / 1000
    return b, ice, si


def basis_series(b, ice, si) -> pd.DataFrame:
    """Базис на каждой минуте Мосбиржи, когда ICE торгуется."""
    m = b[["begin", "close", "secid"]].copy()
    m["t"] = m["begin"] + pd.Timedelta(minutes=1)          # минутка известна в конце
    m = pd.merge_asof(m.sort_values("t"), ice[["known_at", "ts", "ice"]],
                      left_on="t", right_on="known_at", direction="backward")
    m = pd.merge_asof(m.sort_values("t"), si[["known_at", "usd"]],
                      left_on="t", right_on="known_at", direction="backward",
                      suffixes=("", "_si"))
    fresh = (m["t"] - m["known_at"]) <= pd.Timedelta(minutes=10)
    m.loc[~fresh, "ice"] = np.nan
    m["basis"] = (np.log(m["close"]) - np.log(m["ice"] / 1000 * m["usd"])) * 100
    m["d"] = m["begin"].dt.date
    return m


if __name__ == "__main__":
    spec = SPECS["COCOA"]
    b, ice, si = load()
    b["date"] = b["begin"].dt.normalize()
    drift = strategy.daily_drift(b).set_index("date")
    past = drift["drift_pct"].shift(1)
    drift["z"] = (drift["drift_pct"] - past.rolling(60, 20).mean()) / past.rolling(60, 20).std()

    m = basis_series(b, ice, si)
    days = sorted(set(ice["ts"].dt.date) & set(m["d"]))
    cost = spec.cost_pct(float(b["close"].iloc[-1]))
    mins = b["begin"].dt.hour * 60 + b["begin"].dt.minute

    rows = []
    prev_ref = None
    for d in days:
        day_m = m[(m["d"] == d)].set_index("begin")
        valid = day_m.dropna(subset=["basis"])
        ref = prev_ref
        if not valid.empty:
            prev_ref = float(valid["basis"].iloc[-1])      # норма для завтрашнего дня
        ts = pd.Timestamp(d)
        if ref is None or ts not in drift.index or pd.isna(drift.loc[ts, "z"]):
            continue
        z = float(drift.loc[ts, "z"])
        if abs(z) <= THR:
            continue
        side = -1 if z > 0 else 1
        p11 = float(drift.loc[ts, "p_11"])
        day_b = b[b["date"] == ts].set_index("begin")
        cm = strategy.ice_close_minute(d)
        dm = day_b.index.hour * 60 + day_b.index.minute
        p_close = float(day_b["close"].iloc[-1])
        p_ice = float(day_b[dm < cm]["close"].iloc[-1])

        after = valid[valid.index.hour * 60 + valid.index.minute >= 11 * 60 + 45]
        if after.empty:
            continue
        dev0 = float(after["basis"].iloc[0]) - ref           # отклонение при открытии ICE
        conv = after[side * (after["basis"] - ref) >= 0]
        half = after[side * (after["basis"] - ref) >= side * dev0 / 2] if side * dev0 < 0 else conv
        p_conv = float(conv["close"].iloc[0]) if not conv.empty else None
        t_conv = conv.index[0] if not conv.empty else None
        p_half = float(half["close"].iloc[0]) if not half.empty else None
        p_first = float(after["close"].iloc[0])

        def r(px):
            return side * (px / p11 - 1) * 100 - cost

        rows.append(dict(
            d=d, z=z, side=side, dev0=dev0, converged=t_conv is not None,
            hold_conv=((t_conv - pd.Timestamp(f"{d} 11:00")).total_seconds() / 60) if t_conv is not None else np.nan,
            A=r(p_close), B=r(p_ice), C=r(p_conv if p_conv is not None else p_ice),
            D=r(p_conv if p_conv is not None else p_close), E=r(p_first),
            F=r(p_half if p_half is not None else p_ice)))

    t = pd.DataFrame(rows)
    print(f"какао, дней с ICE внутри дня {len(days)} ({days[0]} .. {days[-1]}), "
          f"сделок по сигналу {len(t)}, издержки {cost:.3f}%")
    print(f"отклонение базиса от нормы в момент открытия ICE: медиана {t['dev0'].median():+.2f}%, "
          f"в сторону сделки (против нас) в {(t['side'] * t['dev0'] < 0).mean() * 100:.0f}% случаев")
    print(f"схождение случилось до конца дня в {t['converged'].mean() * 100:.0f}% сделок, "
          f"медиана времени от входа {t['hold_conv'].median():.0f} мин\n")
    k = len(t) // 2
    names = {"A": "закрытие сессии", "B": "закрытие ICE", "C": "схождение, иначе ICE",
             "D": "схождение, иначе вечер", "E": "первый бар ICE 11:50",
             "F": "полсхождения, иначе ICE"}
    print(f"{'выход':>26} {'итог':>8} {'на сделку':>10} {'t':>6} {'1-я пол.':>9} {'2-я пол.':>9} {'прибыльных':>11}")
    print("-" * 84)
    for c, nm in names.items():
        x = t[c]
        tt = x.mean() / (x.std() / np.sqrt(len(x)))
        print(f"{nm:>26} {x.sum():>+7.2f}% {x.mean():>+9.3f}% {tt:>+6.2f} "
              f"{x.iloc[:k].sum():>+8.2f}% {x.iloc[k:].sum():>+8.2f}% {(x > 0).mean() * 100:>10.0f}%")
