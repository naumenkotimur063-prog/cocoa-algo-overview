"""Есть ли второе слепое окно вечером.

ICE закрывается в 20:30 МСК летом и 21:30 зимой, а Мосбиржа торгует до 23:50.
Это три часа без внешнего ориентира - структура та же, что и утром.

Если механизм настоящий, эффект должен быть симметричным. Тогда частота
торговли удвоится без изменения самой идеи.

Проверяем два варианта коррекции вечернего дрейфа:
  A) внутри вечера - тогда сделку можно закрыть до 23:50 и переноса не будет,
  B) на следующее утро - тогда нужен перенос через ночь, от которого
     пользователь отказался, но знать об этом всё равно полезно.

Отсечку берём в 22:00: летом ICE уже закрыт полтора часа, зимой полчаса.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "cache"
COST_PCT = {"COCOA": 0.084, "COFFEE": 0.128}


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def tstat(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    s = pd.concat([x, y], axis=1).dropna()
    if len(s) < 50:
        return np.nan, np.nan, len(s)
    c = s.iloc[:, 0].corr(s.iloc[:, 1])
    return c, c * np.sqrt((len(s) - 2) / max(1e-12, 1 - c**2)), len(s)


def build(asset: str) -> pd.DataFrame:
    bars = pd.read_parquet(CACHE / f"{asset}_m1_front.parquet")
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute

    def at(cut: int) -> pd.Series:
        return bars[mins <= cut].groupby("date")["close"].last()

    d = pd.DataFrame({
        "p_open": bars.groupby("date")["close"].first(),
        "p_11": at(11 * 60),
        "p_2030": at(20 * 60 + 30),
        "p_22": at(22 * 60),
        "p_close": bars.groupby("date")["close"].last(),
    }).dropna()

    # утренний дрейф - для сравнения с известным результатом
    d["morning_drift"] = (d["p_11"] / d["p_open"] - 1) * 100
    d["morning_fwd"] = (d["p_close"] / d["p_11"] - 1) * 100

    # вечернее слепое окно
    d["evening_drift"] = (d["p_22"] / d["p_2030"] - 1) * 100
    d["evening_fwd"] = (d["p_close"] / d["p_22"] - 1) * 100        # вариант A
    d["full_evening"] = (d["p_close"] / d["p_2030"] - 1) * 100

    # что было на следующий день - вариант B
    d["next_open"] = d["p_open"].shift(-1)
    d["next_11"] = d["p_11"].shift(-1)
    d["overnight"] = (d["next_open"] / d["p_close"] - 1) * 100
    d["next_morning"] = (d["next_11"] / d["next_open"] - 1) * 100
    d["to_next_11"] = (d["next_11"] / d["p_close"] - 1) * 100

    return d[(d.filter(like="drift").abs() < 25).all(axis=1)]


if __name__ == "__main__":
    for asset in ("COCOA", "COFFEE"):
        f = CACHE / f"{asset}_m1_front.parquet"
        if not f.exists():
            print(f"{asset}: нет минуток в кэше")
            continue
        d = build(asset)

        hr(f"{asset}: {len(d)} дней")
        print(f"Утренний дрейф (07:00-11:00): ст.откл {d['morning_drift'].std():.2f}%")
        print(f"Вечерний дрейф (20:30-22:00): ст.откл {d['evening_drift'].std():.2f}%")
        print(f"Ход 22:00-закрытие:           ст.откл {d['evening_fwd'].std():.2f}%")

        print(f"\n{'проверка':>42} {'corr':>8} {'t':>8} {'дней':>7}  вывод")
        print("-" * 78)
        tests = [
            ("УТРО (известный результат, для сверки)", "morning_drift", "morning_fwd"),
            ("A. вечерний дрейф -> остаток вечера", "evening_drift", "evening_fwd"),
            ("B. вечерний дрейф -> гэп через ночь", "evening_drift", "overnight"),
            ("B. вечерний дрейф -> утро след. дня", "evening_drift", "next_morning"),
            ("B. вечерний дрейф -> до 11:00 след. дня", "evening_drift", "to_next_11"),
            ("весь вечер 20:30-закр -> утро след.", "full_evening", "next_morning"),
        ]
        for name, xc, yc in tests:
            c, t, n = tstat(d[xc], d[yc])
            if np.isnan(t):
                print(f"{name:>42}      мало данных")
                continue
            verdict = ("ЕСТЬ" if t < -2 else "обратный" if t > 2 else "нет")
            print(f"{name:>42} {c:>+8.3f} {t:>+8.2f} {n:>7}  {verdict}")

    hr("КАК ЧИТАТЬ")
    print("Строка УТРО - контрольная: там эффект заведомо есть, и если она")
    print("не показывает значимость, значит сломан сам расчёт, а не гипотеза.")
    print("\nВариант A интереснее всего: он не требует переноса через ночь")
    print("и удвоил бы частоту торговли той же идеей.")
