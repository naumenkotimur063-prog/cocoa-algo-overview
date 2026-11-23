"""Шаг 4в: главный тест - есть ли в базисе торгуемый сигнал.

Справедливая цена = ICE Cocoa (USD/т) / 1000 * USDRUB.
Базис = (цена на Мосбирже / справедливая цена - 1) * 100%.

Часть базиса структурна: рублёвая ставка высокая, поэтому рублёвый фьючерс на
зарубежный актив обязан торговаться с премией, и премия тем больше, чем дальше
экспирация. Это НЕ сигнал, это стоимость переноса (carry).

Торгуемым может быть только ОТКЛОНЕНИЕ базиса от своей нормы. Поэтому:
  1) считаем базис,
  2) убираем из него зависимость от срока до экспирации (это и есть carry),
  3) проверяем, возвращается ли остаток к среднему,
  4) проверяем, предсказывает ли остаток будущую доходность на Мосбирже.

Пункт 4 - это и есть проверка на наличие преимущества. Если связи нет,
гипотезу закрываем и не тратим на неё время дальше.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def build_daily() -> pd.DataFrame:
    m1 = pd.read_parquet(PROC / "cocoa_m1.parquet")

    # дневные закрытия фронтального контракта на Мосбирже
    moex = m1.groupby("date").agg(
        secid=("secid", "last"), moex=("close", "last"), volume=("volume", "sum")
    ).reset_index()

    # срок до экспирации: берём последний день жизни каждого контракта из сырых данных
    expiry = {}
    for p in sorted(RAW.glob("CC*_d1.parquet")):
        d = pd.read_parquet(p)
        expiry[d["secid"].iloc[0]] = d["begin"].max()
    moex["expiry"] = moex["secid"].map(expiry)
    moex["dte"] = (moex["expiry"] - moex["date"]).dt.days

    ice = pd.read_parquet(RAW / "ice_cocoa_d1.parquet")[["ts_msk", "close"]]
    ice["date"] = ice["ts_msk"].dt.normalize()
    ice = ice.rename(columns={"close": "ice"})[["date", "ice"]]

    si = pd.read_parquet(RAW / "si_d1.parquet")[["date", "usdrub"]]

    df = moex.merge(ice, on="date", how="inner").merge(si, on="date", how="inner")
    df["fair"] = df["ice"] / 1000.0 * df["usdrub"]
    df["basis_pct"] = (df["moex"] / df["fair"] - 1) * 100
    return df.sort_values("date").reset_index(drop=True)


def describe_basis(df: pd.DataFrame) -> None:
    hr("1. БАЗИС: НАСКОЛЬКО ЦЕНА НА МОСБИРЖЕ ОТКЛОНЯЕТСЯ ОТ СПРАВЕДЛИВОЙ")
    b = df["basis_pct"]
    print(f"Совпавших торговых дней: {len(df)}  "
          f"({df['date'].min():%Y-%m-%d} .. {df['date'].max():%Y-%m-%d})")
    print(f"\nБазис, %:  среднее {b.mean():+.2f}   медиана {b.median():+.2f}   "
          f"ст.откл {b.std():.2f}")
    for p in (0.05, 0.25, 0.5, 0.75, 0.95):
        print(f"    {int(p*100):>2}-й перцентиль: {b.quantile(p):+7.2f}%")
    print(f"\nДиапазон: от {b.min():+.2f}% до {b.max():+.2f}%")
    print("\nБазис по годам:")
    for y, g in df.groupby(df["date"].dt.year):
        print(f"    {y}: среднее {g['basis_pct'].mean():+6.2f}%  "
              f"ст.откл {g['basis_pct'].std():5.2f}  дней {len(g)}")


def remove_carry(df: pd.DataFrame) -> pd.DataFrame:
    hr("2. ОТДЕЛЯЕМ СТОИМОСТЬ ПЕРЕНОСА ОТ ОТКЛОНЕНИЯ")
    x = df["dte"].to_numpy(float)
    y = df["basis_pct"].to_numpy(float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    resid = y - fitted
    r2 = 1 - resid.var() / y.var()

    print(f"Базис ~ {intercept:+.2f}% {slope:+.4f}% за каждый день до экспирации")
    print(f"R^2 = {r2:.3f}  -> сроком до экспирации объясняется "
          f"{r2 * 100:.0f}% разброса базиса")
    print(f"\nВ годовом выражении премия составляет "
          f"{slope * 365:+.1f}% - это и есть carry (рублёвая ставка).")
    print(f"\nОстаток после вычета carry: ст.откл {resid.std():.2f}%, "
          f"размах от {resid.min():+.2f}% до {resid.max():+.2f}%")
    df = df.copy()
    df["resid"] = resid
    return df


def mean_reversion(df: pd.DataFrame) -> None:
    hr("3. ВОЗВРАЩАЕТСЯ ЛИ ОСТАТОК К СРЕДНЕМУ")
    r = df["resid"]
    print("Автокорреляция остатка базиса:")
    for lag in (1, 2, 3, 5, 10, 20):
        print(f"    lag {lag:>2} дней: {r.autocorr(lag):+.3f}")

    # скорость возврата: regress d(resid) на resid
    dr = r.diff().dropna()
    lag = r.shift(1).dropna().loc[dr.index]
    beta = np.polyfit(lag, dr, 1)[0]
    half_life = -np.log(2) / np.log(1 + beta) if -1 < beta < 0 else float("nan")
    print(f"\nКоэффициент возврата: {beta:+.4f} в день")
    print(f"Период полураспада отклонения: {half_life:.1f} дней"
          if np.isfinite(half_life) else "\nВозврата к среднему не обнаружено")


def predictive_power(df: pd.DataFrame) -> None:
    hr("4. ГЛАВНОЕ: ПРЕДСКАЗЫВАЕТ ЛИ ОТКЛОНЕНИЕ БУДУЩУЮ ДОХОДНОСТЬ")
    print("Делим дни на 5 групп по величине отклонения базиса и смотрим,")
    print("что цена на Мосбирже делала ДАЛЬШЕ. Если гипотеза верна, при высоком")
    print("отклонении (фьючерс дорог) последующая доходность должна быть ниже.\n")

    d = df.copy()
    for n in (1, 3, 5, 10):
        d[f"fwd{n}"] = d["moex"].shift(-n) / d["moex"] - 1

    d["bucket"] = pd.qcut(d["resid"], 5, labels=["1 дёшев", "2", "3", "4", "5 дорог"])

    print(f"{'группа':>12} {'дней':>6} {'сред.откл':>11} "
          f"{'доходн +1д':>12} {'+3д':>9} {'+5д':>9} {'+10д':>9}")
    print("-" * 74)
    for name, g in d.groupby("bucket", observed=True):
        print(f"{str(name):>12} {len(g):>6} {g['resid'].mean():>10.2f}% "
              f"{g['fwd1'].mean() * 100:>11.2f}% {g['fwd3'].mean() * 100:>8.2f}% "
              f"{g['fwd5'].mean() * 100:>8.2f}% {g['fwd10'].mean() * 100:>8.2f}%")

    print("\nКорреляция отклонения с будущей доходностью (нужен ЗНАЧИМЫЙ минус):")
    for n in (1, 3, 5, 10):
        sub = d[["resid", f"fwd{n}"]].dropna()
        c = sub["resid"].corr(sub[f"fwd{n}"])
        t = c * np.sqrt((len(sub) - 2) / max(1e-9, 1 - c**2))
        verdict = "ЗНАЧИМО" if abs(t) > 2 else "шум"
        print(f"    горизонт {n:>2} дн: corr {c:+.3f}  t={t:+5.2f}  {verdict}")


if __name__ == "__main__":
    df = build_daily()
    describe_basis(df)
    df = remove_carry(df)
    mean_reversion(df)
    predictive_power(df)
    df.to_parquet(PROC / "basis_daily.parquet", index=False)
    print(f"\nсохранено -> {PROC / 'basis_daily.parquet'}")
