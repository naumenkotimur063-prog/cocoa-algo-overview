"""Шаг 4д: внутридневная версия сигнала - та, которую можно торговать без переноса.

Мосбиржа торгует какао с 07:00, ICE открывается только в 11:00 МСК. Значит
каждое утро цена на Мосбирже 4 часа дрейфует, имея на руках лишь вчерашнее
закрытие ICE. К 11:00 накапливается расхождение со "старой" справедливой ценой.

Вопрос: что происходит после открытия ICE?
  вариант А - Мосбиржа откатывает к справедливой цене (утренний дрейф = шум,
              его надо продавать/покупать против),
  вариант Б - ICE подтягивается к Мосбирже (утренний дрейф несёт информацию,
              его надо поддерживать).

Оба варианта торгуемы внутри дня, но требуют ПРОТИВОПОЛОЖНЫХ действий,
поэтому определить, какой из них верен, обязательно.

Важно: среднее значение базиса берём только по ПРОШЛЫМ дням (скользящее окно),
иначе в сигнал протечёт знание будущего и результат будет фиктивным.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"

ICE_OPEN_HOUR = 11
LOOKBACK = 20  # дней для скользящей нормы базиса


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def price_at(day_df: pd.DataFrame, hour: int, minute: int = 0) -> float:
    """Последняя цена не позже указанного времени."""
    mask = (day_df["begin"].dt.hour * 60 + day_df["begin"].dt.minute) <= hour * 60 + minute
    return day_df.loc[mask, "close"].iloc[-1] if mask.any() else np.nan


def build() -> pd.DataFrame:
    m1 = pd.read_parquet(PROC / "cocoa_m1.parquet")
    ice_h = pd.read_parquet(RAW / "ice_cocoa_h1.parquet")
    # Курс берём НА МОМЕНТ 11:00, а не на закрытие дня. Дневное закрытие в 11:00
    # ещё неизвестно, и его подстановка была бы заглядыванием в будущее: цена
    # какао на Мосбирже = ICE * USDRUB, поэтому внутридневное движение курса
    # попадало бы в сигнал напрямую.
    si_i = pd.read_parquet(RAW / "si_m10.parquet")
    at_11 = si_i[si_i["begin"].dt.hour * 60 + si_i["begin"].dt.minute
                 <= ICE_OPEN_HOUR * 60]
    si = (at_11.sort_values("begin").groupby("date", as_index=False)
          .last()[["date", "usdrub"]])

    # последнее закрытие ICE за каждый календарный день
    ice_h["date"] = ice_h["ts_msk"].dt.normalize()
    ice_close = ice_h.groupby("date")["close"].last().rename("ice_close")

    rows = []
    for date, g in m1.groupby("date"):
        g = g.sort_values("begin")
        rows.append({
            "date": date,
            # первая сделка дня, а не цена в 07:05: в утренней сессии сделок
            # часто нет вообще (0.3% дневного объёма), и фиксированное время
            # оставляло бы NaN на большинстве дней
            "p_open": g["close"].iloc[0],
            "p_ice_open": price_at(g, ICE_OPEN_HOUR),
            "p_14": price_at(g, 14),
            "p_18": price_at(g, 18),
            "p_close": g["close"].iloc[-1],
        })
    df = pd.DataFrame(rows)

    # вчерашнее закрытие ICE - то, что известно рынку утром до 11:00
    ice_prev = ice_close.shift(1).reset_index().rename(columns={"ice_close": "ice_prev"})
    df = df.merge(ice_prev, on="date", how="left").merge(si, on="date", how="left")
    df["ice_prev"] = df["ice_prev"].ffill()
    df["usdrub"] = df["usdrub"].ffill()

    df["fair_stale"] = df["ice_prev"] / 1000.0 * df["usdrub"]
    df["basis_1100"] = (df["p_ice_open"] / df["fair_stale"] - 1) * 100

    # норма базиса ТОЛЬКО по прошлым дням - без этого будет заглядывание в будущее
    df["norm"] = df["basis_1100"].shift(1).rolling(LOOKBACK, min_periods=10).mean()
    df["dev"] = df["basis_1100"] - df["norm"]

    df["morning_drift"] = (df["p_ice_open"] / df["p_open"] - 1) * 100
    df["overnight_gap"] = (df["p_open"] / df["p_close"].shift(1) - 1) * 100
    df["ret_11_14"] = (df["p_14"] / df["p_ice_open"] - 1) * 100
    df["ret_11_18"] = (df["p_18"] / df["p_ice_open"] - 1) * 100
    df["ret_11_close"] = (df["p_close"] / df["p_ice_open"] - 1) * 100
    return df.dropna(subset=["dev", "ret_11_close"]).reset_index(drop=True)


def report(df: pd.DataFrame, signal: str, label: str) -> None:
    hr(label)
    d = df.copy()
    d["bucket"] = pd.qcut(d[signal], 5, labels=["1 низ", "2", "3", "4", "5 верх"])

    print(f"{'группа':>10} {'дней':>6} {'сред.сигнал':>13} "
          f"{'11->14':>9} {'11->18':>9} {'11->закр':>10}")
    print("-" * 62)
    for name, g in d.groupby("bucket", observed=True):
        print(f"{str(name):>10} {len(g):>6} {g[signal].mean():>12.2f}% "
              f"{g['ret_11_14'].mean():>8.2f}% {g['ret_11_18'].mean():>8.2f}% "
              f"{g['ret_11_close'].mean():>9.2f}%")

    print(f"\n{'горизонт':>12} {'corr':>8} {'t':>8}   вердикт")
    print("-" * 50)
    for col, name in [("ret_11_14", "11->14"), ("ret_11_18", "11->18"),
                      ("ret_11_close", "11->закрытие")]:
        sub = d[[signal, col]].dropna()
        c = sub[signal].corr(sub[col])
        t = c * np.sqrt((len(sub) - 2) / max(1e-12, 1 - c**2))
        print(f"{name:>12} {c:>+8.3f} {t:>+8.2f}   "
              f"{'ЗНАЧИМО' if abs(t) > 2 else 'шум'}")


def joint_control(df: pd.DataFrame) -> None:
    """Ставим базис и утренний дрейф в одну регрессию: кто из них несёт сигнал."""
    hr("В) СОВМЕСТНАЯ ПРОВЕРКА: БАЗИС ПРОТИВ ГОЛОГО ДВИЖЕНИЯ ЦЕНЫ")
    d = df[["dev", "morning_drift", "overnight_gap", "ret_11_close"]].dropna()
    y = d["ret_11_close"].to_numpy()
    print(f"Наблюдений: {len(d)} (по одному на день, окна не перекрываются)")
    print(f"Корреляция базиса с утренним дрейфом: "
          f"{d['dev'].corr(d['morning_drift']):+.3f}\n")

    for label, cols in [
        ("только базис            ", ["dev"]),
        ("только утренний дрейф   ", ["morning_drift"]),
        ("только ночной гэп       ", ["overnight_gap"]),
        ("все три вместе          ", ["dev", "morning_drift", "overnight_gap"]),
    ]:
        X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in cols])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        s2 = resid @ resid / (len(y) - X.shape[1])
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        parts = "  ".join(
            f"{c}: t={beta[i + 1] / se[i + 1]:+.2f}" for i, c in enumerate(cols)
        )
        print(f"  {label} {parts}   R^2={1 - resid.var() / y.var():.3f}")

    print("\n  Если 'dev' сохраняет |t|>2 в последней строке - базис несёт")
    print("  собственную информацию, а не пересказывает движение цены.")


if __name__ == "__main__":
    df = build()
    print(f"Дней с полными данными: {len(df)}  "
          f"({df['date'].min():%Y-%m-%d} .. {df['date'].max():%Y-%m-%d})")
    print(f"Утренний дрейф до открытия ICE: медиана |{df['morning_drift'].abs().median():.2f}|%, "
          f"ст.откл {df['morning_drift'].std():.2f}%")
    print(f"Ход с 11:00 до закрытия:        медиана |{df['ret_11_close'].abs().median():.2f}|%, "
          f"ст.откл {df['ret_11_close'].std():.2f}%")

    report(df, "dev",
           "А) СИГНАЛ = ОТКЛОНЕНИЕ ОТ СТАРОЙ СПРАВЕДЛИВОЙ ЦЕНЫ НА 11:00\n"
           "   (нужен минус: дорого утром -> падает после открытия ICE)")
    report(df, "morning_drift",
           "Б) СИГНАЛ = ПРОСТО УТРЕННИЙ ДРЕЙФ ОТ ПЕРВОЙ СДЕЛКИ ДО 11:00\n"
           "   (контроль: работает ли базис лучше, чем голое движение цены)")
    joint_control(df)

    df.to_parquet(PROC / "intraday_basis.parquet", index=False)
    print(f"\nсохранено -> {PROC / 'intraday_basis.parquet'}")
