"""Где на самом деле кончается слепое окно.

Считалось, что ICE открывается в 11:00 МСК, и сигнал режется там. Проверка
меток времени показала другое: ICE открывается в 08:45 UTC, то есть 11:45 МСК
летом и 12:45 зимой (США переводят часы, Россия нет).

Отсюда два вопроса:
  1. Не ошибка ли отсечка на 11:00 - может, стоит брать больше слепого окна?
  2. Верно ли вчерашнее объяснение, будто отсечка 11:09 губительна из-за
     захвата минут после открытия ICE? Если ICE открывается в 11:45,
     то 11:09 - всё ещё слепое окно, и объяснение неверно.

Сканируем время отсечки и смотрим, где сигнал сильнее. Если механизм понят
верно, сила должна расти до открытия ICE и падать после: захватывая минуты
ПОСЛЕ открытия, мы измеряем часть того схождения, которое хотим торговать.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "cache"
LOOKBACK, ENTRY_Z = 60, 1.0

# Издержки в % от номинала, из src/specs.py
COST_PCT = {"COCOA": 0.084, "COFFEE": 0.128}

# Время отсечки в минутах от полуночи МСК
CUTOFFS = [(h, m) for h in (9, 10, 11, 12, 13)
           for m in (0, 15, 30, 45)] + [(14, 0)]


def daily(bars: pd.DataFrame, cut_min: int) -> pd.DataFrame:
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    gm = bars[mins <= cut_min].groupby("date")
    gd = bars.groupby("date")
    d = pd.DataFrame({
        "p_open": gm["close"].first(), "p_cut": gm["close"].last(),
        "p_close": gd["close"].last(),
    }).dropna()
    d["drift"] = (d["p_cut"] / d["p_open"] - 1) * 100
    d["fwd"] = (d["p_close"] / d["p_cut"] - 1) * 100
    return d[(d["drift"].abs() < 25) & (d["fwd"].abs() < 25)]


def evaluate(d: pd.DataFrame, cost: float) -> tuple[float, float, int, float]:
    x, y = d["drift"].to_numpy(), d["fwd"].to_numpy()
    c = np.corrcoef(x, y)[0, 1]
    t = c * np.sqrt((len(x) - 2) / max(1e-12, 1 - c**2))

    past = d["drift"].shift(1)
    z = (d["drift"] - past.rolling(LOOKBACK, min_periods=20).mean()) \
        / past.rolling(LOOKBACK, min_periods=20).std()
    side = np.where(z > ENTRY_Z, -1, np.where(z < -ENTRY_Z, 1, 0))
    pnl = pd.Series(side * d["fwd"] - np.abs(side) * cost, index=d.index).dropna()
    sh = pnl.mean() / pnl.std() * np.sqrt(252) if pnl.std() > 0 else np.nan
    return t, pnl.sum(), int((side != 0).sum()), sh


if __name__ == "__main__":
    print("ICE открывается в 11:45 МСК летом и 12:45 зимой.")
    print("Если механизм понят верно, сигнал должен усиливаться до открытия")
    print("и слабеть после - захват минут после открытия съедает то самое")
    print("схождение, которое мы хотим поймать.\n")

    for asset in ("COCOA", "COFFEE"):
        f = CACHE / f"{asset}_m1_front.parquet"
        if not f.exists():
            print(f"{asset}: нет минуток в кэше, пропуск\n")
            continue
        bars = pd.read_parquet(f)
        cost = COST_PCT[asset]

        print(f"{'=' * 72}\n{asset}\n{'=' * 72}")
        print(f"{'отсечка':>9} {'дней':>6} {'t':>8} {'сделок':>8} "
              f"{'сумма':>9} {'Sharpe':>8}   ")
        print("-" * 62)

        rows = []
        for h, m in CUTOFFS:
            d = daily(bars, h * 60 + m)
            if len(d) < 100:
                continue
            t, total, n, sh = evaluate(d, cost)
            rows.append({"time": f"{h:02d}:{m:02d}", "t": t, "total": total,
                         "n": n, "sh": sh, "days": len(d)})

        best_t = min(rows, key=lambda r: r["t"])
        best_s = max(rows, key=lambda r: r["sh"] if np.isfinite(r["sh"]) else -9)
        for r in rows:
            mark = ""
            if r["time"] == "11:00":
                mark = "  <- сейчас в стратегии"
            elif r["time"] == best_t["time"]:
                mark = "  <- сильнейшая t"
            elif r["time"] == best_s["time"]:
                mark = "  <- лучший Sharpe"
            print(f"{r['time']:>9} {r['days']:>6} {r['t']:>+8.2f} {r['n']:>8} "
                  f"{r['total']:>+8.1f}% {r['sh']:>8.2f}{mark}")
        print()

    print("=" * 72)
    print("ВНИМАНИЕ: выбирать отсечку по этой таблице - подгонка. Таблица нужна,")
    print("чтобы понять МЕХАНИЗМ: совпадает ли точка перелома с открытием ICE.")
    print("Если да - объяснение верно. Если перелом в другом месте - мы чего-то")
    print("не понимаем, и трогать рабочую отсечку нельзя.")
