"""САМОСТОЯТЕЛЬНАЯ стратегия: пассивная котировка одной стороны с отступом.

К утренней стратегии отношения не имеет. Идея своя: выставляем лимитную заявку
на d тиков от текущей цены и ждём налива. Если налили - значит цена пришла
к нам, то есть отклонилась. Ставка на то, что отклонение частично отыграется.

Чем это отличается от маркет-мейкинга, который мы уже отвергли: там котируются
ОБЕ стороны и позиция нейтральна, здесь одна сторона и берётся направленный
риск. Отбор при этом другой: нас наливают на откате, а не на проходе сквозь.

Экономика лучше, чем у входа по рынку:
  вход по рынку, выход по рынку   4.32 руб (комиссия 2.32 + спред 2 тика)
  вход пассивно, выход по рынку   3.32 руб (спред платим только на выходе)
  вход и выход пассивно           2.32 руб (только комиссия)
плюс сам вход на d тиков лучше рынка.

Главный вопрос теста: чему равно E[движение | налили] и перекрывает ли оно
издержки. Проверяем без всякого сигнала - если базовая механика не работает,
никакой сигнал её не спасёт.

Допущение об исполнении консервативное: считаем налив, только если цена
прошла уровень НАСКВОЗЬ на тик глубже. При касании в реальности мы стояли бы
в конце очереди и налива могло не быть.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.specs import SPECS  # noqa: E402

CACHE = ROOT / "data" / "cache"
LIQ = (11 * 60 + 45, 20 * 60 + 30)
FEE_SIDE = {"COCOA": 1.16, "COFFEE": 0.78}


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def load(asset: str) -> pd.DataFrame:
    b = pd.read_parquet(CACHE / f"{asset}_m1_front.parquet").copy()
    b["min"] = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    b["gap"] = b["begin"].diff().dt.total_seconds() / 60
    b["ok"] = (b["min"] >= LIQ[0]) & (b["min"] < LIQ[1]) & (b["gap"] <= 5)
    return b.reset_index(drop=True)


def test(b: pd.DataFrame, spec, fee: float, d: int, hold: int,
         side: int) -> dict:
    """Ставим заявку на d тиков от цены, ждём налива в течение hold минут,
    затем держим ещё hold минут и выходим. side=+1 покупка, -1 продажа."""
    ref = b["close"].to_numpy()
    hi, lo = b["high"].to_numpy(), b["low"].to_numpy()
    ok = b["ok"].to_numpy()
    n = len(b)
    tick, pv = spec.tick, spec.point_value

    limit = ref - side * d * tick
    fills, rets = 0, []
    i = 0
    while i < n - 2 * hold:
        if not ok[i]:
            i += 1
            continue
        # окно ожидания налива
        w = slice(i + 1, i + 1 + hold)
        if not ok[w].all():
            i += 1
            continue
        hit = (lo[w] <= limit[i] - tick) if side > 0 else (hi[w] >= limit[i] + tick)
        if not hit.any():
            i += 1
            continue

        j = i + 1 + int(np.argmax(hit))
        exit_i = min(j + hold, n - 1)
        if not ok[j:exit_i].all():
            i = j + 1
            continue
        rets.append(side * (ref[exit_i] - limit[i]) * pv)
        fills += 1
        i = exit_i + 1          # позиции не накладываются

    if not rets:
        return {"fills": 0}
    r = np.array(rets)
    cost_aggr = 2 * fee + spec.tick_value      # выход по рынку
    cost_pass = 2 * fee                        # оба конца пассивно
    return {"fills": fills, "gross": r.mean(),
            "net_aggr": r.mean() - cost_aggr, "net_pass": r.mean() - cost_pass,
            "total_aggr": (r - cost_aggr).sum(), "win": (r > cost_aggr).mean() * 100}


if __name__ == "__main__":
    for asset in ("COCOA", "COFFEE"):
        f = CACHE / f"{asset}_m1_front.parquet"
        if not f.exists():
            continue
        b, spec, fee = load(asset), SPECS[asset], FEE_SIDE[asset]

        hr(f"{asset}: издержки круга — по рынку {spec.cost_rt():.2f}, "
           f"пассивно внутрь {2 * fee + spec.tick_value:.2f}, "
           f"полностью пассивно {2 * fee:.2f} руб")
        print(f"{'отступ':>8} {'удерж.':>8} {'сторона':>9} {'наливов':>9} "
              f"{'сырой ход':>11} {'выход рынок':>13} {'выход пассив':>14}")
        print("-" * 78)

        for d in (3, 5, 8, 12, 20):
            for hold in (15, 30, 60):
                for side, slbl in ((1, "покупка"), (-1, "продажа")):
                    r = test(b, spec, fee, d, hold, side)
                    if r["fills"] < 50:
                        continue
                    print(f"{d:>6} т {hold:>6} м {slbl:>9} {r['fills']:>9,} "
                          f"{r['gross']:>+10.2f} {r['net_aggr']:>+12.2f} "
                          f"{r['net_pass']:>+13.2f}")
            print()
