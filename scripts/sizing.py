"""Подбор размера позиции под фактический капитал.

Гарантийное обеспечение берём НЕ из справочника биржи, а из реального ответа
API по счёту: 75 контрактов требовали initial_margin 100 442.29 руб, то есть
1 339.23 руб на контракт (а не 2 250, как я закладывал в первом бэктесте).
Maintenance ровно вдвое меньше.

Результат бэктеста в рублях от капитала не зависит вообще - он зависит только
от числа контрактов. Капитал определяет две вещи: хватает ли ГО и укладывается
ли просадка в лимит.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"

MARGIN_INIT = 100_442.29 / 75      # 1 339.23 руб/контракт, из ответа API
MARGIN_MAINT = 50_221.14 / 75      # 669.62 руб/контракт
DD_LIMIT_PCT = 25.0

# Историческая просадка занижает будущую: правило большого пальца - закладывать
# двукратный запас, потому что бэктест видел лишь один вариант развития событий
DD_SAFETY = 2.0


def load_backtest_pnl() -> pd.Series:
    """PnL по дням при 8 контрактах - как в backtest.py."""
    d = pd.read_parquet(PROC / "backtest.parquet")
    return d["pnl"] / 8.0          # приводим к одному контракту


if __name__ == "__main__":
    per_contract = load_backtest_pnl()
    total_1c = per_contract.sum()
    eq = per_contract.cumsum()
    dd_1c = (eq.cummax() - eq).max()

    print("=" * 74)
    print("НА ОДИН КОНТРАКТ (из бэктеста, 1.8 года)")
    print("=" * 74)
    print(f"  итог:               {total_1c:+10,.0f} руб")
    print(f"  макс. просадка:     {dd_1c:10,.0f} руб")
    print(f"  ГО начальное:       {MARGIN_INIT:10,.0f} руб  (факт из API)")
    print(f"  ГО поддерживающее:  {MARGIN_MAINT:10,.0f} руб")

    print("\n" + "=" * 74)
    print("СРАВНЕНИЕ: 100 000 против фактических 88 471")
    print("=" * 74)
    print(f"{'капитал':>10} {'конт.':>7} {'ГО':>10} {'ГО % кап':>10} "
          f"{'итог':>12} {'годовых':>9} {'просадка':>10} {'DD %':>7}")
    print("-" * 74)

    for capital in (100_000.0, 88_471.0):
        for n in (8,):
            margin = n * MARGIN_INIT
            total = total_1c * n
            dd = dd_1c * n
            print(f"{capital:>10,.0f} {n:>7} {margin:>10,.0f} "
                  f"{margin / capital * 100:>9.1f}% {total:>+12,.0f} "
                  f"{total / capital / 1.8 * 100:>8.1f}% {dd:>10,.0f} "
                  f"{dd / capital * 100:>6.1f}%")

    print("\n" + "=" * 74)
    print("СКОЛЬКО КОНТРАКТОВ ВЛЕЗАЕТ В 88 471 руб")
    print("=" * 74)
    capital = 88_471.0
    dd_limit = capital * DD_LIMIT_PCT / 100

    print(f"Лимит просадки: {DD_LIMIT_PCT:.0f}% = {dd_limit:,.0f} руб")
    print(f"Запас на занижение исторической просадки: x{DD_SAFETY:.0f}\n")
    print(f"{'конт.':>7} {'ГО':>10} {'% капитала':>12} {'ожид. просадка':>16} "
          f"{'% кап':>8}  вердикт")
    print("-" * 74)

    for n in (2, 4, 6, 8, 12, 16, 20):
        margin = n * MARGIN_INIT
        dd_expected = dd_1c * n * DD_SAFETY
        ok_margin = margin < capital * 0.5          # не больше половины в ГО
        ok_dd = dd_expected < dd_limit
        verdict = ("ок" if ok_margin and ok_dd else
                   "ГО слишком много" if not ok_margin else "просадка выше лимита")
        print(f"{n:>7} {margin:>10,.0f} {margin / capital * 100:>11.1f}% "
              f"{dd_expected:>15,.0f} {dd_expected / capital * 100:>7.1f}%  {verdict}")

    print("\n" + "=" * 74)
    print("ВЫВОД")
    print("=" * 74)
    print("Падение капитала со 100 000 до 88 471 (на 12%) на реализацию не влияет:")
    print("8 контрактов требуют 10 714 руб ГО - это 12% капитала вместо 11%.")
    print("Ограничивает не капитал, а доверие к сигналу: 103 сделки - мало.")
