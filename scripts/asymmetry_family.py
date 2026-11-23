"""Асимметрия отката на всём семействе товаров ICE.

Гипотеза, объясняющая пассивную продажу: 88% открытого интереса - физлица,
преимущественно в лонге. На росте они докупают и создают перелёты, которые
гаснут; на падении не шортят, а пересиживают, поэтому перелёты вниз слабее.

Если объяснение верное, асимметрия должна быть на ВСЁМ семействе, а не только
на какао. Проверяем прямым методом - без симуляции наливов, потому что для
сахара и сока минутных данных нет, а предположения об исполнении в неликвиде
дают ложные результаты (мы это уже проходили).

Метод: после движения на N сигм вверх и вниз смотрим, что было дальше.
Все величины в процентах, чтобы инструменты были сопоставимы.

Обязательная защита: разбивка по объёму бара. Прыжок между bid и ask сам
создаёт видимость отката, и в неликвиде это доминирует.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "cache"
LIQ = (11 * 60 + 45, 20 * 60 + 30)
ASSETS = {"COCOA": "какао", "COFFEE": "кофе", "SUGR": "сахар", "ORANGE": "сок"}


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def prepare(asset: str) -> pd.DataFrame | None:
    f = CACHE / f"{asset}_m10.parquet"
    if not f.exists():
        return None
    b = pd.read_parquet(f).sort_values("begin").reset_index(drop=True)
    b["min"] = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    b["gap"] = b["begin"].diff().dt.total_seconds() / 60
    b = b[(b["min"] >= LIQ[0]) & (b["min"] < LIQ[1])].reset_index(drop=True)

    b["mv"] = ((b["close"] / b["close"].shift(3) - 1) * 100).where(
        b["gap"].rolling(3).max() <= 20)
    b["fwd"] = ((b["close"].shift(-6) / b["close"] - 1) * 100).where(
        b["gap"].shift(-6).rolling(6).max().le(20).shift(-5))
    return b.dropna(subset=["mv", "fwd"])


if __name__ == "__main__":
    hr("АСИММЕТРИЯ ОТКАТА: движение за 30 мин -> что было следующий час")
    print("Гасим движение: после роста ждём падения, после падения роста.")
    print("Положительное число = откат в нашу пользу.\n")
    print(f"{'актив':>8} {'баров':>8} {'дрейф':>8} {'после РОСТА':>13} "
          f"{'после ПАДЕНИЯ':>15} {'асимметрия':>12}")
    print("-" * 74)

    store = {}
    for code, name in ASSETS.items():
        b = prepare(code)
        if b is None or len(b) < 500:
            print(f"{name:>8}  нет данных")
            continue
        sd = b["mv"].std()
        drift = b["fwd"].mean()
        up = b[b["mv"] >= 2 * sd]
        dn = b[b["mv"] <= -2 * sd]
        if len(up) < 50 or len(dn) < 50:
            continue
        # откат = движение против исходного, за вычетом общего дрейфа
        after_up = -(up["fwd"].mean() - drift)
        after_dn = (dn["fwd"].mean() - drift)
        store[code] = b
        print(f"{name:>8} {len(b):>8,} {drift:>+7.3f}% {after_up:>+12.3f}% "
              f"{after_dn:>+14.3f}% {after_up - after_dn:>+11.3f}%")

    hr("ПРОВЕРКА НА АРТЕФАКТ: то же с разбивкой по объёму бара")
    print("Если откат сильнее в тонких барах - это прыжок между bid и ask,\n"
          "а не поведение участников.\n")
    for code, b in store.items():
        sd = b["mv"].std()
        drift = b["fwd"].mean()
        up = b[b["mv"] >= 2 * sd].copy()
        if len(up) < 90:
            continue
        q = up["volume"].quantile([0, 1 / 3, 2 / 3, 1.0]).values
        cells = []
        for i, (a, c) in enumerate(zip(q[:-1], q[1:])):
            s = up[(up["volume"] >= a) & (up["volume"] <= c)]
            cells.append(-(s["fwd"].mean() - drift) if len(s) >= 20 else np.nan)
        print(f"{ASSETS[code]:>8}: медианный объём бара {up['volume'].median():>7,.0f}   "
              f"тонкие {cells[0]:+.3f}%   средние {cells[1]:+.3f}%   "
              f"плотные {cells[2]:+.3f}%")

    hr("КАК ЧИТАТЬ")
    print("Гипотеза подтвердится, если у всех инструментов откат ПОСЛЕ РОСТА")
    print("заметно сильнее отката после падения, и при этом эффект НЕ растёт")
    print("к тонким барам. Если растёт - это микроструктурный шум.")
