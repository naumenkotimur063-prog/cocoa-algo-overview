"""Пассивный вход в утреннюю стратегию вместо входа по рынку.

Сейчас мы входим в 11:00 по рынку, платя спред. Альтернатива - выставить
лимитную заявку с отступом и ждать налива.

Почему для НАШЕЙ стратегии это работает иначе, чем в маркет-мейкинге.
Там пассивная заявка исполняется, когда ты неправ: схема нейтральна, и цену
тащит поток. Наш сигнал - возврат к среднему. Если он говорит "шортить,
утром переросло", то продажа ВЫШЕ текущей цены исполнится тогда, когда
отклонение усилилось, то есть в лучшей точке для возврата, а не в худшей.
Отбор переворачивается с отрицательного на положительный.

Выигрыш двойной: не платим спред (экономия 1 тик) и входим на d тиков лучше.
Плата - НЕИСПОЛНЕНИЕ: если цена сразу пойдёт в сторону возврата, мы
останемся вне рынка и пропустим прибыльную сделку. Это и меряем.

Два допущения об исполнении:
  «касание»   - налили, если цена дошла до уровня. Оптимистично: очередь
                в стакане игнорируется.
  «прошли насквозь» - налили, только если цена прошла уровень на тик глубже.
                Консервативно и ближе к реальности при задержке 20 мс.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.specs import SPECS  # noqa: E402

CACHE = ROOT / "data" / "cache"
LOOKBACK, ENTRY_Z = 60, 1.0
FEE_SIDE = {"COCOA": 1.16, "COFFEE": 0.78}      # биржа + брокер за одну сторону


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def build(asset: str) -> pd.DataFrame:
    b = pd.read_parquet(CACHE / f"{asset}_m1_front.parquet").copy()
    b["d"] = b["begin"].dt.date
    b["min"] = b["begin"].dt.hour * 60 + b["begin"].dt.minute

    morning = b[(b["min"] >= 7 * 60) & (b["min"] <= 11 * 60)].groupby("d")
    day = pd.DataFrame({
        "p_open": morning["close"].first(),
        "p_11": morning["close"].last(),
        "p_close": b.groupby("d")["close"].last(),
    }).dropna()
    day["drift"] = (day["p_11"] / day["p_open"] - 1) * 100
    past = day["drift"].shift(1)
    z = (day["drift"] - past.rolling(LOOKBACK, min_periods=20).mean()) \
        / past.rolling(LOOKBACK, min_periods=20).std()
    day["z"] = z
    day["side"] = np.where(z > ENTRY_Z, -1, np.where(z < -ENTRY_Z, 1, 0))
    return day.dropna(subset=["z"]), b


def run(day: pd.DataFrame, bars: pd.DataFrame, spec, fee: float,
        offset_ticks: float, fill_until: int, through: bool) -> dict:
    """offset_ticks=0 и вход по рынку - это текущая стратегия."""
    tr = day[day["side"] != 0]
    win = bars[(bars["min"] > 11 * 60) & (bars["min"] <= fill_until)]
    hi = win.groupby("d")["high"].max()
    lo = win.groupby("d")["low"].min()

    rows = []
    for dt, r in tr.iterrows():
        side, p11 = int(r["side"]), float(r["p_11"])
        limit = p11 - side * offset_ticks * spec.tick
        eps = spec.tick if through else 0.0

        if side < 0:                       # шорт: продаём выше
            filled = hi.get(dt, -np.inf) >= limit + eps
        else:                              # лонг: покупаем ниже
            filled = lo.get(dt, np.inf) <= limit - eps

        if not filled:
            rows.append({"filled": 0, "pnl": 0.0})
            continue
        # выход по рынку на закрытии: комиссия + переход через спред
        gross = side * (float(r["p_close"]) - limit) * spec.point_value
        cost = 2 * fee + spec.tick_value
        rows.append({"filled": 1, "pnl": gross - cost})

    d = pd.DataFrame(rows)
    n = len(d)
    return {"signals": n, "fills": int(d["filled"].sum()),
            "fill_rate": d["filled"].mean() * 100,
            "total": d["pnl"].sum(),
            "per_signal": d["pnl"].mean(),
            "per_fill": d[d["filled"] == 1]["pnl"].mean() if d["filled"].any() else np.nan}


if __name__ == "__main__":
    for asset in ("COCOA", "COFFEE"):
        f = CACHE / f"{asset}_m1_front.parquet"
        if not f.exists():
            continue
        day, bars = build(asset)
        spec, fee = SPECS[asset], FEE_SIDE[asset]
        n_sig = int((day["side"] != 0).sum())

        hr(f"{asset}: сигналов {n_sig} за {len(day)} дней")

        # текущий вариант: вход по рынку в 11:00
        tr = day[day["side"] != 0]
        gross = tr["side"] * (tr["p_close"] - tr["p_11"]) * spec.point_value
        base = (gross - spec.cost_rt()).sum()
        print(f"СЕЙЧАС (вход по рынку в 11:00): итог {base:+,.0f} руб, "
              f"на сделку {base / n_sig:+,.0f} руб, издержки {spec.cost_rt():.2f} руб\n")

        for through in (False, True):
            lbl = "прошли насквозь (консервативно)" if through else "касание (оптимистично)"
            print(f"Исполнение: {lbl}")
            print(f"{'отступ':>8} {'окно':>9} {'налив':>8} {'сделок':>8} "
                  f"{'итог':>12} {'на сигнал':>12} {'на сделку':>12}")
            print("-" * 76)
            for off in (0, 2, 5, 10):
                for until, ulbl in ((14 * 60, "до 14:00"), (18 * 60, "до 18:00")):
                    r = run(day, bars, spec, fee, off, until, through)
                    mark = " <-- лучше" if r["total"] > base else ""
                    print(f"{off:>6} т {ulbl:>9} {r['fill_rate']:>7.0f}% "
                          f"{r['fills']:>8} {r['total']:>+11,.0f} "
                          f"{r['per_signal']:>+11,.0f} {r['per_fill']:>+11,.0f}{mark}")
            print()
