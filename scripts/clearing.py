"""Есть ли предсказуемый поток вокруг клирингов.

Гипотеза: перед клирингом участники с нехваткой средств вынуждены сокращать
позиции. Это поток по принуждению, а не по мнению о цене, поэтому он может
двигать цену предсказуемо, а после клиринга давление снимается и цена
возвращается.

Проверяем по порядку:
  1. КОГДА клиринги на самом деле. Предполагаемое расписание (14:00-14:05
     и 18:45-19:05) в данных не подтверждалось: разрывов в эти минуты
     не находилось. Сначала ищем перерывы фактически, а не по справочнику.
  2. Есть ли аномалия объёма и волатильности перед перерывом.
  3. Гасится ли предклиринговое движение после.

Оценка шансов низкая: клиринги приходятся на часы работы ICE, а там мы уже
трижды не нашли неэффективности. Проверяем для полноты.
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


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def minute_bars(asset: str) -> pd.DataFrame:
    b = pd.read_parquet(CACHE / f"{asset}_m1_front.parquet")
    b["d"] = b["begin"].dt.date
    b["min"] = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    return b


def find_breaks(b: pd.DataFrame) -> pd.Series:
    """Минуты, в которые сделок нет чаще всего - это и есть перерывы."""
    days = b["d"].nunique()
    present = b.groupby("min")["d"].nunique()
    full = pd.Series(0, index=range(7 * 60, 23 * 60 + 50))
    share = (present.reindex(full.index).fillna(0) / days * 100)
    return share


def px_at(b: pd.DataFrame, minute: int) -> pd.Series:
    """Последняя цена не позже указанной минуты, по дням."""
    s = b[b["min"] <= minute]
    return s.groupby("d")["close"].last()


if __name__ == "__main__":
    for asset in ("COCOA", "COFFEE"):
        f = CACHE / f"{asset}_m1_front.parquet"
        if not f.exists():
            continue
        b = minute_bars(asset)
        cost = COST[asset]

        hr(f"{asset}: {b['d'].nunique()} дней")

        share = find_breaks(b)
        quiet = share[share < 40].sort_index()
        print("Минуты, где сделки есть менее чем в 40% дней (кандидаты в перерывы):")
        if quiet.empty:
            print("   таких минут нет — торги идут непрерывно")
        else:
            runs, cur = [], [quiet.index[0]]
            for m in quiet.index[1:]:
                if m == cur[-1] + 1:
                    cur.append(m)
                else:
                    runs.append(cur)
                    cur = [m]
            runs.append(cur)
            for r in runs:
                if len(r) >= 2:
                    print(f"   {r[0] // 60:02d}:{r[0] % 60:02d}-{r[-1] // 60:02d}:"
                          f"{r[-1] % 60:02d}  ({len(r)} мин, сделки в "
                          f"{share[r].mean():.0f}% дней)")

        print("\nАктивность вокруг предполагаемых клирингов (доля дней со сделками):")
        for label, mins in (("14:00", range(13 * 60 + 55, 14 * 60 + 11)),
                            ("18:45", range(18 * 60 + 40, 19 * 60 + 11))):
            vals = [f"{share.get(m, 0):.0f}" for m in mins]
            print(f"   вокруг {label}: {' '.join(vals)}")

        # объём в минутах перед клирингом против обычного
        print("\nОбъём за 30 минут ДО клиринга против среднего по дню:")
        avg = b.groupby("d")["volume"].mean()
        for label, start, stop in (("14:00", 13 * 60 + 30, 14 * 60),
                                   ("18:45", 18 * 60 + 15, 18 * 60 + 45)):
            w = b[(b["min"] >= start) & (b["min"] < stop)].groupby("d")["volume"].mean()
            ratio = (w / avg).dropna()
            print(f"   перед {label}: x{ratio.mean():.2f} "
                  f"(медиана x{ratio.median():.2f})")

        hr(f"{asset}: гасится ли предклиринговое движение")
        print(f"{'клиринг':>10} {'дней':>7} {'corr':>8} {'t':>7} "
              f"{'заработок':>11} {'после изд.':>12}")
        print("-" * 62)
        for label, pre_a, pre_b, post in (("14:00", 13 * 60 + 30, 14 * 60, 14 * 60 + 35),
                                          ("18:45", 18 * 60 + 15, 18 * 60 + 45, 19 * 60 + 20)):
            p0, p1, p2 = px_at(b, pre_a), px_at(b, pre_b), px_at(b, post)
            d = pd.DataFrame({"p0": p0, "p1": p1, "p2": p2}).dropna()
            d["pre"] = (d["p1"] / d["p0"] - 1) * 100
            d["post"] = (d["p2"] / d["p1"] - 1) * 100
            d = d[(d["pre"].abs() < 15) & (d["post"].abs() < 15)]
            if len(d) < 100:
                print(f"{label:>10} мало дней")
                continue
            c = d["pre"].corr(d["post"])
            t = c * np.sqrt((len(d) - 2) / max(1e-12, 1 - c**2))
            g = (-np.sign(d["pre"]) * d["post"]).mean()
            print(f"{label:>10} {len(d):>7} {c:>+8.3f} {t:>+7.2f} "
                  f"{g:>+10.4f}% {g - cost:>+11.4f}%")
