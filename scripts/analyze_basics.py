"""Шаг 2б: базовая статистика инструмента.

Отвечаем на три вопроса, от которых зависит, имеет ли смысл всё остальное:
  1) Покрывает ли типичное движение цены издержки в 2.32 руб на круг?
  2) Отличается ли поведение в часы, когда ICE закрыт, от часов, когда он открыт?
  3) Есть ли в минутных доходностях автокорреляция (то есть хоть какое-то
     предсказуемое поведение), или это чистый мартингал?
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

# Издержки на круг, руб/контракт (Финам 0.45 + биржа 0.71, вход и выход)
COMMISSION_RT = 2.32
TICK_RUB = 1.0  # шаг цены 0.1 руб/кг * лот 10 кг

# Основная сессия ICE Cocoa (Нью-Йорк) в МСК, приблизительно
ICE_OPEN_H, ICE_CLOSE_H = 11, 20


def hr(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def daily_stats(df: pd.DataFrame) -> None:
    hr("1. ДНЕВНАЯ ВОЛАТИЛЬНОСТЬ ПРОТИВ ИЗДЕРЖЕК")

    d = df.groupby("date").agg(
        high=("high", "max"), low=("low", "min"),
        open=("open", "first"), close=("close", "last"),
        volume=("volume", "sum"),
    )
    d["range_rub"] = (d["high"] - d["low"]) * 10.0
    d["range_pct"] = (d["high"] - d["low"]) / d["close"] * 100
    d["move_pct"] = (d["close"] - d["open"]).abs() / d["open"] * 100

    q = d["range_rub"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    print(f"Дневной диапазон (High-Low), руб на контракт:")
    for p, v in q.items():
        print(f"    {int(p*100):>3}-й перцентиль: {v:8.1f} руб   "
              f"= {v / COMMISSION_RT:6.1f}x издержек на круг")
    print(f"\nМедианный дневной диапазон в %: {d['range_pct'].median():.2f}%")
    print(f"Медианный |ход| закрытие-открытие: {d['move_pct'].median():.2f}%")
    print(f"Дней, где диапазон меньше издержек: "
          f"{(d['range_rub'] < COMMISSION_RT).sum()} из {len(d)}")
    print(f"\nСредний дневной объём: {d['volume'].mean():,.0f} контрактов")


def horizon_stats(df: pd.DataFrame) -> None:
    hr("2. КАКОЙ ГОРИЗОНТ НУЖЕН, ЧТОБЫ ПЕРЕКРЫТЬ ИЗДЕРЖКИ")

    valid = df["ret_rub"].notna()
    print(f"{'гориз.':>8} {'медиана |ход|':>14} {'сред |ход|':>12} "
          f"{'P(|ход| > 2.32₽)':>17} {'P(|ход| > 6₽)':>14}")
    print("-" * 72)

    for n in (1, 5, 15, 30, 60, 120, 240):
        # ход за n минут внутри одного контракта
        fwd = (df["close"].shift(-n) - df["close"]) * 10.0
        same = df["secid"].shift(-n) == df["secid"]
        gap_ok = (df["begin"].shift(-n) - df["begin"]).dt.total_seconds() / 60 <= n * 3
        m = fwd[valid & same & gap_ok].abs().dropna()
        print(f"{n:>6} м {m.median():>13.1f}₽ {m.mean():>11.1f}₽ "
              f"{(m > COMMISSION_RT).mean() * 100:>16.1f}% "
              f"{(m > 6.0).mean() * 100:>13.1f}%")


def hourly_profile(df: pd.DataFrame) -> None:
    hr("3. ПРОФИЛЬ ПО ЧАСАМ МСК  (ICE Cocoa открыт примерно 11:45-20:30)")

    df = df.copy()
    df["hour"] = df["begin"].dt.hour
    g = df.groupby("hour").agg(
        vol_sum=("volume", "sum"),
        bars=("volume", "size"),
        abs_ret=("ret_rub", lambda s: s.abs().mean()),
    )
    g["vol_share"] = g["vol_sum"] / g["vol_sum"].sum() * 100

    print(f"{'час':>5} {'доля объёма':>13} {'сред |ход| за мин':>19} {'ICE':>6}")
    print("-" * 50)
    for h, row in g.iterrows():
        flag = "открыт" if ICE_OPEN_H <= h < ICE_CLOSE_H else "ЗАКРЫТ"
        bar = "#" * int(row["vol_share"] * 2)
        print(f"{h:>3}:00 {row['vol_share']:>11.1f}% {row['abs_ret']:>17.2f}₽ "
              f"{flag:>7}  {bar}")

    blind = g[(g.index < ICE_OPEN_H) | (g.index >= ICE_CLOSE_H)]
    live = g[(g.index >= ICE_OPEN_H) & (g.index < ICE_CLOSE_H)]
    print(f"\nICE ЗАКРЫТ:  {blind['vol_share'].sum():5.1f}% объёма, "
          f"сред |ход| {blind['abs_ret'].mean():.2f}₽/мин")
    print(f"ICE открыт:  {live['vol_share'].sum():5.1f}% объёма, "
          f"сред |ход| {live['abs_ret'].mean():.2f}₽/мин")


def martingale_test(df: pd.DataFrame) -> None:
    hr("4. ЭТО МАРТИНГАЛ? (проверка идеи 'открывай в любую сторону')")

    r = df["ret_rub"].dropna()
    mean, sd, n = r.mean(), r.std(), len(r)
    t = mean / (sd / np.sqrt(n))

    print(f"Минутных доходностей:      {n:,}")
    print(f"Среднее (руб/контракт):    {mean:+.5f}")
    print(f"Стд. отклонение:           {sd:.3f}")
    print(f"t-статистика среднего:     {t:+.2f}   "
          f"({'значимо' if abs(t) > 2 else 'НЕ значимо, среднее неотличимо от нуля'})")
    print(f"\nОжидание случайной сделки = среднее*0 - издержки = -{COMMISSION_RT:.2f} руб")

    print("\nАвтокорреляция минутных доходностей:")
    for lag in (1, 2, 3, 5, 10, 30, 60):
        ac = r.autocorr(lag)
        mark = "  <-- заметно" if abs(ac) > 0.03 else ""
        print(f"    lag {lag:>3}: {ac:+.4f}{mark}")

    print("\n  (значения около нуля = будущее не выводится из прошлых приращений,")
    print("   значит направление надо брать из чего-то ВНЕШНЕГО, а не из самой цены)")


if __name__ == "__main__":
    df = pd.read_parquet(PROC / "cocoa_m1.parquet")
    print(f"Данные: {df['begin'].min():%Y-%m-%d} .. {df['begin'].max():%Y-%m-%d}, "
          f"{len(df):,} минуток, {df['date'].nunique()} торговых дней")
    print(f"Издержки на круг (Финам): {COMMISSION_RT} руб = {COMMISSION_RT / TICK_RUB:.1f} тика")

    daily_stats(df)
    horizon_stats(df)
    hourly_profile(df)
    martingale_test(df)
