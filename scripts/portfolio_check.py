"""Портфель из какао и кофе против одного какао.

Сахар и сок в расчёт не берём: при обороте 107 и 99 млн руб/день спред там
заметно шире одного тика, и заложенные 0.08% издержек к ним неприменимы.
Их результат в softs_correlation.py завышен, и торговать их нельзя.

Здесь считаем только то, что реально торгуемо.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"


def sharpe(x: pd.Series) -> float:
    return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan


if __name__ == "__main__":
    pnl = pd.read_csv(PROC / "softs_pnl.csv", index_col=0, parse_dates=True)

    # общие дни, где есть данные по обоим торгуемым инструментам
    pair = pnl[["COCOA", "COFFEE"]].dropna()
    print(f"Общих торговых дней: {len(pair)}  "
          f"({pair.index.min():%Y-%m-%d} .. {pair.index.max():%Y-%m-%d})\n")

    print(f"{'вариант':>28} {'дней в позиции':>16} {'сумма, %':>10} "
          f"{'Sharpe':>8} {'макс.просадка':>15}")
    print("-" * 82)

    variants = {
        "только какао": pair["COCOA"],
        "только кофе": pair["COFFEE"],
        "оба, по половине размера": pair.mean(axis=1),
        "оба, полным размером": pair.sum(axis=1),
    }
    for name, s in variants.items():
        eq = s.cumsum()
        dd = (eq.cummax() - eq).max()
        active = int((s != 0).sum())
        print(f"{name:>28} {active:>16} {s.sum():>9.1f}% {sharpe(s):>8.2f} "
              f"{dd:>14.1f}%")

    print(f"\nКорреляция результатов какао и кофе: "
          f"{pair['COCOA'].corr(pair['COFFEE']):+.3f}")

    both = ((pair["COCOA"] != 0) & (pair["COFFEE"] != 0)).sum()
    only1 = ((pair["COCOA"] != 0) ^ (pair["COFFEE"] != 0)).sum()
    none = ((pair["COCOA"] == 0) & (pair["COFFEE"] == 0)).sum()
    print(f"\nДней с сигналом по обоим сразу: {both}")
    print(f"Дней с сигналом только по одному: {only1}")
    print(f"Дней без сигналов:                {none}")
    print(f"\nДоля дней в рынке: одно какао {(pair['COCOA'] != 0).mean() * 100:.0f}%, "
          f"пара {((pair['COCOA'] != 0) | (pair['COFFEE'] != 0)).mean() * 100:.0f}%")

    print("\nВАЖНО: цифры по кофе получены на 10-минутках с упрощённой моделью")
    print("издержек. Прежде чем торговать, кофе нужно проверить так же тщательно,")
    print("как какао: минутные данные, замер реального спреда по стакану,")
    print("проверка на заглядывание в будущее, сетка устойчивости.")
