"""Кластеризуются ли резкие движения какао и даёт ли это торговый сигнал.

Идея процесса Хоукса: каждое событие повышает интенсивность последующих,
поэтому резкие движения идут кластерами. В литературе для акций и индексов
вероятность скачка около 1% в спокойный период и до 15% внутри кластера.

Оцениваем НЕПАРАМЕТРИЧЕСКИ - не подгоняя ядро и не предполагая его форму,
а просто считая условные частоты по состояниям. Так честнее: параметрическая
модель может показать красивую подгонку там, где данных на неё не хватает.

Ключевое разделение, которое нельзя смазывать:
  ИНТЕНСИВНОСТЬ (когда) - это то, что моделирует Хоукс, и она может быть
    предсказуема, но сама по себе денег не приносит;
  НАПРАВЛЕНИЕ (куда) - то, что нужно для заработка, и Хоукс о нём молчит.

Поэтому меряем обе величины отдельно:
  |ход| вперёд  - предсказуема ли ВЕЛИЧИНА (полезно как фильтр для издержек),
  ход со знаком - предсказуемо ли НАПРАВЛЕНИЕ (это и был бы скальпинг).

Урок сахара и вечернего окна: всё проверяем с разбивкой по объёму, иначе
прыжок между bid и ask выдаст себя за закономерность.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "cache"
COST = {"COCOA": 0.085, "COFFEE": 0.128}

BAR = "5min"
LOOKBACK = 12          # баров в окне подсчёта интенсивности (60 мин)
HORIZON = 6            # баров вперёд (30 мин)
K_EVENT = 2.0          # событие = |ход| выше K сигм

# Только часы с приличной ликвидностью: в тонкие часы прыжок по спреду
# сам создаёт ложные "события" и ложную кластеризацию.
LIQUID = (11 * 60 + 45, 20 * 60 + 30)


def hr(t: str) -> None:
    print(f"\n{'=' * 76}\n{t}\n{'=' * 76}")


def prepare(asset: str) -> pd.DataFrame:
    b = pd.read_parquet(CACHE / f"{asset}_m1_front.parquet").set_index("begin")
    d = pd.DataFrame({"px": b["close"].resample(BAR).last(),
                      "vol": b["volume"].resample(BAR).sum()}).dropna().reset_index()
    d = d.rename(columns={"begin": "ts"})
    d["min"] = d["ts"].dt.hour * 60 + d["ts"].dt.minute
    d["gap"] = d["ts"].diff().dt.total_seconds() / 60

    d["ret"] = (d["px"].pct_change() * 100).where(d["gap"] <= 10)
    # сигма считается по ПРОШЛЫМ данным - иначе определение события
    # заглядывало бы в будущее
    d["sd"] = d["ret"].shift(1).rolling(500, min_periods=100).std()
    d["event"] = (d["ret"].abs() > K_EVENT * d["sd"]).astype(float)

    # интенсивность: сколько событий было в предыдущие LOOKBACK баров
    d["intensity"] = d["event"].shift(1).rolling(LOOKBACK).sum()

    # что было дальше
    fwd = d["px"].shift(-HORIZON) / d["px"] - 1
    ok = d["gap"].shift(-HORIZON).rolling(HORIZON).max() <= 10
    d["fwd"] = (fwd * 100).where(ok.shift(-HORIZON + 1))
    d["fwd_abs"] = d["fwd"].abs()
    d["fwd_event"] = (d["event"].shift(-1).rolling(HORIZON)
                      .sum().shift(-HORIZON + 1) > 0).astype(float)
    return d


if __name__ == "__main__":
    for asset in ("COCOA", "COFFEE"):
        f = CACHE / f"{asset}_m1_front.parquet"
        if not f.exists():
            continue
        d = prepare(asset)
        liq = d[(d["min"] >= LIQUID[0]) & (d["min"] < LIQUID[1])].dropna(
            subset=["intensity", "fwd", "ret"])
        cost = COST[asset]

        hr(f"{asset}: {len(liq):,} баров по {BAR} в ликвидные часы "
           f"({LIQUID[0] // 60}:{LIQUID[0] % 60:02d}-{LIQUID[1] // 60}:00 МСК)")
        base_ev = liq["fwd_event"].mean() * 100
        print(f"Событие = |ход за 5 мин| > {K_EVENT} сигм. Доля событий: "
              f"{liq['event'].mean() * 100:.1f}%")
        print(f"Безусловная вероятность события в следующие "
              f"{HORIZON * 5} мин: {base_ev:.1f}%")

        print(f"\n1. ПРЕДСКАЗУЕМА ЛИ ИНТЕНСИВНОСТЬ (это и есть эффект Хоукса)")
        print(f"{'событий за час':>16} {'баров':>9} {'P(событие)':>12} "
              f"{'во сколько раз':>15} {'сред |ход|':>12}")
        print("-" * 70)
        for lo, hi, lbl in ((0, 0, "0 (тихо)"), (1, 1, "1"), (2, 2, "2"),
                            (3, 4, "3-4"), (5, 99, "5 и больше")):
            s = liq[(liq["intensity"] >= lo) & (liq["intensity"] <= hi)]
            if len(s) < 100:
                continue
            p = s["fwd_event"].mean() * 100
            print(f"{lbl:>16} {len(s):>9,} {p:>11.1f}% {p / base_ev:>14.2f}x "
                  f"{s['fwd_abs'].mean():>11.3f}%")

        print(f"\n2. ПРЕДСКАЗУЕМО ЛИ НАПРАВЛЕНИЕ (это и нужно для скальпинга)")
        print("Внутри кластера смотрим, продолжается движение или разворачивается.\n")
        print(f"{'событий за час':>16} {'баров':>9} {'ход по знаку посл.':>20} "
              f"{'t':>8} {'после изд.':>12}")
        print("-" * 72)
        for lo, hi, lbl in ((0, 0, "0 (тихо)"), (1, 2, "1-2"), (3, 99, "3 и больше")):
            s = liq[(liq["intensity"] >= lo) & (liq["intensity"] <= hi)].dropna(
                subset=["ret", "fwd"])
            if len(s) < 100:
                continue
            signed = np.sign(s["ret"]) * s["fwd"]      # + значит продолжение
            t = signed.mean() / signed.std() * np.sqrt(len(signed))
            print(f"{lbl:>16} {len(s):>9,} {signed.mean():>+19.4f}% {t:>+8.2f} "
                  f"{signed.mean() - cost:>+11.4f}%")

        print(f"\n3. ПРОВЕРКА НА АРТЕФАКТ: то же с разбивкой по объёму бара")
        hi_int = liq[liq["intensity"] >= 3]
        if len(hi_int) > 150:
            q = hi_int["vol"].quantile([0, 1 / 3, 2 / 3, 1.0]).values
            print(f"{'объём бара':>24} {'баров':>9} {'ход по знаку':>15} "
                  f"{'сред |ход|':>12}")
            print("-" * 64)
            for i, (a, bnd) in enumerate(zip(q[:-1], q[1:])):
                s = hi_int[(hi_int["vol"] >= a) & (hi_int["vol"] <= bnd)]
                if len(s) < 40:
                    continue
                signed = (np.sign(s["ret"]) * s["fwd"]).dropna()
                lbl = ["тонкие", "средние", "плотные"][i]
                print(f"{lbl:>24} {len(s):>9,} {signed.mean():>+14.4f}% "
                      f"{s['fwd_abs'].mean():>11.3f}%")
