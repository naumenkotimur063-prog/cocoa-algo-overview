"""Шаг 3: проверка идеи "открывай в любую сторону, волатильность вывезет".

Берём реальные минутные данные какао за 2 года и открываем позиции в СЛУЧАЙНУЮ
сторону в случайные моменты, с разными схемами тейк/стоп. Считаем результат
дважды: без издержек и с издержками.

Смысл: если без издержек результат около нуля, а с издержками он ровно на
величину издержек ниже - значит волатильность не даёт преимущества, она даёт
только разброс. Ровно это и утверждает теория; проверяем на фактах.

Выход считаем по ЦЕНАМ ЗАКРЫТИЯ баров, а не по high/low: если в одном баре
задет и тейк, и стоп, порядок неизвестен, и любое допущение перекосит
результат в свою сторону. По закрытиям такой неоднозначности нет.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

N_TRADES = 40_000
MAX_HOLD = 240          # максимум 4 часа в позиции
COST_AGGRESSIVE = 4.32  # комиссия 2.32 + два перехода через спред
SEED = 20260908


def simulate(close: np.ndarray, contract: np.ndarray, tp: float, sl: float,
             rng: np.random.Generator) -> np.ndarray:
    """PnL в рублях на контракт, без издержек. Цены уже в рублях на контракт."""
    n = len(close)
    starts = rng.integers(0, n - MAX_HOLD - 1, size=N_TRADES)
    sides = rng.choice(np.array([1.0, -1.0]), size=N_TRADES)

    pnl = np.empty(N_TRADES)
    for i in range(N_TRADES):
        s, side = starts[i], sides[i]
        entry = close[s]
        win = close[s + 1 : s + 1 + MAX_HOLD]
        # не переходим границу контракта - там скачок базиса, а не движение цены
        same = contract[s + 1 : s + 1 + MAX_HOLD] == contract[s]
        if not same.all():
            win = win[: int(np.argmin(same))]
        if len(win) == 0:
            pnl[i] = 0.0
            continue

        move = (win - entry) * side
        hit_tp = np.flatnonzero(move >= tp)
        hit_sl = np.flatnonzero(move <= -sl)
        t_tp = hit_tp[0] if hit_tp.size else np.inf
        t_sl = hit_sl[0] if hit_sl.size else np.inf

        if t_tp == np.inf and t_sl == np.inf:
            pnl[i] = move[-1]          # вышли по таймауту
        else:
            pnl[i] = move[int(min(t_tp, t_sl))]
    return pnl


if __name__ == "__main__":
    df = pd.read_parquet(PROC / "cocoa_m1.parquet")
    close = (df["close"].to_numpy() * 10.0)          # руб на контракт
    contract = pd.factorize(df["secid"])[0]

    print(f"Данные: {df['begin'].min():%Y-%m-%d} .. {df['begin'].max():%Y-%m-%d}, "
          f"{len(df):,} минуток")
    print(f"Сделок на каждую схему: {N_TRADES:,}, сторона выбирается монеткой")
    print(f"Издержки на круг: {COST_AGGRESSIVE} руб/контракт\n")

    schemes = [
        ("симметрично",        20.0,  20.0),
        ("тейк=стоп, узко",    10.0,  10.0),
        ("тейк=стоп, широко",  50.0,  50.0),
        ("МАЛЫЙ тейк, большой стоп",  5.0,  45.0),
        ("малый тейк, огромный стоп", 5.0, 200.0),
        ("большой тейк, малый стоп",  50.0,  5.0),
        ("тейк без стопа",     15.0, 10_000.0),
    ]

    print(f"{'схема':>27} {'winrate':>9} {'БЕЗ издержек':>15} {'С издержками':>15} "
          f"{'итог 40k сделок':>17}")
    print("-" * 90)

    rng = np.random.default_rng(SEED)
    for name, tp, sl in schemes:
        pnl = simulate(close, contract, tp, sl, rng)
        net = pnl - COST_AGGRESSIVE
        print(f"{name:>27} {(pnl > 0).mean() * 100:>8.1f}% "
              f"{pnl.mean():>+14.3f}₽ {net.mean():>+14.3f}₽ "
              f"{net.sum():>+16,.0f}₽")

    print("\n" + "=" * 90)
    print("Колонка 'БЕЗ издержек' - около нуля во всех схемах: случайная сторона")
    print("не даёт преимущества, сколько бы ни было волатильности.")
    print("Колонка 'С издержками' - ровно на величину издержек ниже. Это и есть")
    print("твой ожидаемый результат: минус комиссия на каждой сделке.")
    print("Обрати внимание на схему с малым тейком: winrate под 90%, а итог минусовой.")
