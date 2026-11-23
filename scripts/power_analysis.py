"""Сколько времени нужно набирать данные, чтобы форвард-тест что-то доказал.

Считаем по фактическому распределению сделок из истории, а не на глаз.

Ключевая величина - Sharpe: он измеряет отношение доходности к разбросу
в единицу ВРЕМЕНИ, поэтому именно он определяет скорость накопления
доказательств. Ожидаемая t-статистика растёт как Sharpe * sqrt(лет),
и порогом обычно берут |t| > 2.

Отвечаем на три разных вопроса, их часто путают:
  1. когда можно ОТЛИЧИТЬ стратегию от нуля (полное доказательство с нуля),
  2. когда можно ЗАМЕТИТЬ, что она сломалась (ранняя тревога),
  3. когда накопится достаточно, чтобы рискнуть небольшими деньгами.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from dawn_paper import pnl_at  # noqa: E402
from src import strategy  # noqa: E402
from verify_thresholds import journal_from_history  # noqa: E402

DAYS_PER_MONTH = 21
THRESHOLDS = [0.5, 0.75, 1.0, 1.5]


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def daily_series(j: pd.DataFrame, assets: list[str], thr: float) -> pd.Series:
    """Совокупный результат по дням, все инструменты вместе."""
    parts = [pnl_at(j, a, thr) for a in assets]
    parts = [p for p in parts if not p.empty]
    return pd.concat(parts).groupby(level=0).sum().sort_index()


def sharpe(x: pd.Series) -> float:
    return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan


if __name__ == "__main__":
    j = pd.concat([journal_from_history(a) for a in strategy.TRADED],
                  ignore_index=True)

    hr("1. СКОРОСТЬ НАКОПЛЕНИЯ ДОКАЗАТЕЛЬСТВ")
    print("Sharpe на истории и через сколько месяцев ожидается |t| > 2,")
    print("если вживую всё пойдёт так же, как в бэктесте.\n")
    print(f"{'порог':>7} {'сделок/мес':>12} {'Sharpe какао':>14} "
          f"{'Sharpe кофе':>13} {'Sharpe вместе':>15} {'месяцев до t=2':>16}")
    print("-" * 80)

    best = None
    for thr in THRESHOLDS:
        both = daily_series(j, strategy.TRADED, thr)
        s_both = sharpe(both)
        s_cocoa = sharpe(pnl_at(j, "COCOA", thr))
        s_coffee = sharpe(pnl_at(j, "COFFEE", thr))
        per_month = (both != 0).mean() * DAYS_PER_MONTH
        months = (2 / s_both) ** 2 * 12 if s_both > 0 else np.inf
        mark = "  <- основной" if thr == strategy.ENTRY_Z else ""
        print(f"{thr:>7} {per_month:>12.1f} {s_cocoa:>14.2f} {s_coffee:>13.2f} "
              f"{s_both:>15.2f} {months:>16.1f}{mark}")
        if best is None or s_both > best[1]:
            best = (thr, s_both)

    hr("2. ЧТО МОЖНО СКАЗАТЬ ЧЕРЕЗ N МЕСЯЦЕВ (порог 1.0, оба инструмента)")
    both = daily_series(j, strategy.TRADED, strategy.ENTRY_Z)
    s = sharpe(both)
    tr = both[both != 0]
    mean, sd = tr.mean(), tr.std()
    per_month = (both != 0).mean() * DAYS_PER_MONTH

    print(f"Ожидаемая средняя сделка: {mean:+,.0f} руб, разброс {sd:,.0f} руб")
    print(f"Сделок в месяц: {per_month:.1f}   Sharpe: {s:.2f}\n")
    print(f"{'месяцев':>9} {'сделок':>8} {'ожид. итог':>13} "
          f"{'ошибка оценки':>15} {'ожид. |t|':>11} {'что можно сказать':>22}")
    print("-" * 82)

    for months in (1, 2, 3, 6, 12, 24):
        n = per_month * months
        total = mean * n
        se = sd / np.sqrt(n)
        t = mean / se
        if t < 1:
            verdict = "почти ничего"
        elif t < 1.5:
            verdict = "слабый намёк"
        elif t < 2:
            verdict = "похоже на правду"
        elif t < 3:
            verdict = "подтверждено"
        else:
            verdict = "надёжно подтверждено"
        print(f"{months:>9} {n:>8.0f} {total:>+12,.0f}₽ {se * np.sqrt(n):>14,.0f}₽ "
              f"{t:>11.2f} {verdict:>22}")

    hr("3. РАННЯЯ ТРЕВОГА: когда станет ясно, что стратегия НЕ работает")
    print("Обратная задача. Если преимущества нет вообще, результат будет")
    print("болтаться вокруг нуля. Считаем границу: какой убыток за N месяцев")
    print("уже нельзя списать на невезение при работающей стратегии.\n")
    print(f"{'месяцев':>9} {'сделок':>8} {'ожидаем':>12} "
          f"{'нижняя граница 95%':>21}  вывод при уходе ниже")
    print("-" * 78)
    for months in (1, 2, 3, 6, 12):
        n = per_month * months
        total = mean * n
        lo = total - 1.645 * sd * np.sqrt(n)
        print(f"{months:>9} {n:>8.0f} {total:>+11,.0f}₽ {lo:>+20,.0f}₽  "
              f"{'останавливаться рано' if months < 3 else 'пора пересматривать'}")

    hr("ВЫВОД")
    print(f"Полное доказательство с нуля: около {(2 / s) ** 2 * 12:.0f} месяцев.")
    print("Это честная цифра для Sharpe около единицы, и она большая.")
    print("\nНо форвард-тест решает более простую задачу: не доказать стратегию")
    print("заново, а проверить, что вживую она ведёт себя как в бэктесте.")
    print("Для этого хватает 2-3 месяцев: к этому сроку накопится 20-30 сделок,")
    print("и станет видно, попадают ли winrate и средняя сделка в ожидаемый")
    print("коридор. Резкое расхождение обнаружится и раньше.")
