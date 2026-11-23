"""Шаг 4е: бэктест внутридневной стратегии на параметрах пользователя.

  капитал        100 000 руб
  просадка       лимит 25% (25 000 руб)
  перенос        запрещён, всё закрывается до конца сессии
  издержки       4.32 руб на контракт за круг (агрессивный вход и выход)

Правило простое и НЕ подгоняется под историю - это принципиально. Любой
параметр, подобранный по всем данным, даёт красивую кривую, которая не
повторится вживую. Поэтому:
  - порог входа фиксированный (1 стандартное отклонение), не оптимизируется,
  - нормировка сигнала считается по прошлым дням скользящим окном,
  - результат отдельно показан на первых 60% и последних 40% истории;
    вторая часть - это данные, которых правило "не видело" при разработке.

Логика: в 11:00 (открытие ICE) входим ПРОТИВ утреннего отклонения,
закрываемся на закрытии сессии.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

CAPITAL = 100_000.0
MAX_DD_RUB = 25_000.0
COST_RT = 4.32          # руб на контракт за круг
MARGIN = 2_250.0        # ГО на контракт, повышенная категория
LOOKBACK = 60           # окно нормировки сигнала, дней
ENTRY_Z = 1.0           # порог входа в стандартных отклонениях
CONTRACTS = 8           # ~18% капитала в ГО


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def zscore_past(s: pd.Series, win: int) -> pd.Series:
    """Нормировка ТОЛЬКО по прошлым значениям: shift(1) убирает текущий день."""
    past = s.shift(1)
    mu = past.rolling(win, min_periods=20).mean()
    sd = past.rolling(win, min_periods=20).std()
    return (s - mu) / sd


def run(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["z_dev"] = zscore_past(d["dev"], LOOKBACK)
    d["z_drift"] = zscore_past(d["morning_drift"], LOOKBACK)
    # Базис исключён из торгового правила: после устранения заглядывания
    # в будущее он потерял значимость в совместной регрессии (t=-1.21),
    # и все 15 убыточных комбинаций в проверке устойчивости приходились
    # именно на него. Утренний дрейф значимость сохранил (t=-2.17) и
    # прибылен на всех 90 проверенных настройках.
    d["signal"] = -d["z_drift"]                         # минус = гасим движение

    d["position"] = np.where(d["signal"] > ENTRY_Z, 1,
                     np.where(d["signal"] < -ENTRY_Z, -1, 0))

    # доход в рублях на контракт: цена в руб/кг, лот 10 кг
    d["move_rub"] = (d["p_close"] - d["p_ice_open"]) * 10.0
    d["gross"] = d["position"] * d["move_rub"] * CONTRACTS
    d["cost"] = np.abs(d["position"]) * COST_RT * CONTRACTS
    d["pnl"] = d["gross"] - d["cost"]
    d["equity"] = CAPITAL + d["pnl"].cumsum()
    d["dd"] = d["equity"].cummax() - d["equity"]
    return d.dropna(subset=["signal"]).reset_index(drop=True)


def stats(d: pd.DataFrame, label: str) -> None:
    t = d[d["position"] != 0]
    if t.empty:
        print(f"{label:>16}: сделок нет")
        return

    pnl = t["pnl"]
    total = pnl.sum()
    years = (d["date"].max() - d["date"].min()).days / 365.25
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    daily = d["pnl"]
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.inf
    maxdd = (d["equity"].cummax() - d["equity"]).max()

    print(f"{label:>16}: {len(t):>4} сделок за {years:.1f} г | "
          f"итог {total:>+9,.0f}₽ | {total / CAPITAL / max(years, 0.01) * 100:>+6.1f}%/год | "
          f"Sharpe {sharpe:>5.2f} | winrate {(pnl > 0).mean() * 100:>4.1f}% | "
          f"PF {pf:>4.2f} | макс.просадка {maxdd:>7,.0f}₽")


if __name__ == "__main__":
    df = pd.read_parquet(PROC / "intraday_basis.parquet")
    d = run(df)

    hr("БЭКТЕСТ: гасим утреннее отклонение, вход 11:00, выход на закрытии")
    print(f"Капитал {CAPITAL:,.0f}₽ | {CONTRACTS} контрактов "
          f"({CONTRACTS * MARGIN:,.0f}₽ ГО = {CONTRACTS * MARGIN / CAPITAL * 100:.0f}% капитала)")
    print(f"Порог входа |z| > {ENTRY_Z} | издержки {COST_RT}₽/контракт за круг "
          f"= {COST_RT * CONTRACTS:.0f}₽ за сделку")
    print(f"Период: {d['date'].min():%Y-%m-%d} .. {d['date'].max():%Y-%m-%d}, "
          f"{len(d)} дней\n")

    split = int(len(d) * 0.6)
    stats(d, "ВСЯ ИСТОРИЯ")
    stats(d.iloc[:split].copy(), "первые 60%")
    stats(d.iloc[split:].copy(), "последние 40%")

    hr("ПРОВЕРКА НА СЛУЧАЙНОСТЬ: то же правило, но сторона выбирается монеткой")
    rng = np.random.default_rng(20260908)
    rand_totals = []
    for _ in range(2000):
        side = rng.choice([-1, 1], size=len(d))
        p = np.where(d["position"] != 0, side, 0)
        rand_totals.append((p * d["move_rub"] * CONTRACTS
                            - np.abs(p) * COST_RT * CONTRACTS).sum())
    real = d["pnl"].sum()
    pct = (np.array(rand_totals) < real).mean() * 100
    print(f"Результат стратегии:            {real:>+12,.0f}₽")
    print(f"Случайная сторона, медиана:     {np.median(rand_totals):>+12,.0f}₽")
    print(f"Случайная сторона, 95-й перц.:  {np.percentile(rand_totals, 95):>+12,.0f}₽")
    print(f"\nСтратегия лучше {pct:.1f}% случайных вариантов "
          f"({'сигнал есть' if pct > 95 else 'НЕ отличима от случайной'})")

    hr("ЛИМИТ ПРОСАДКИ")
    maxdd = d["dd"].max()
    print(f"Максимальная просадка: {maxdd:,.0f}₽ = {maxdd / CAPITAL * 100:.1f}% капитала")
    print(f"Твой лимит:            {MAX_DD_RUB:,.0f}₽ = 25%")
    print("Вердикт:", "укладывается" if maxdd < MAX_DD_RUB
          else f"ПРЕВЫШЕН - нужно снизить размер до "
               f"{int(CONTRACTS * MAX_DD_RUB / maxdd)} контрактов")

    d.to_parquet(PROC / "backtest.parquet", index=False)
