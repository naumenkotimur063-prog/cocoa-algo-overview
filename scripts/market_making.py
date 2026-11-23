"""Маркет-мейкинг с отступом от бестов: верхняя граница возможного.

Наивный сбор спреда на какао невозможен арифметически: спред 1 тик (1 руб),
а комиссия за круг 2.32 руб. Поймав ВЕСЬ спред, теряешь 1.32 руб. Поэтому
котировать надо с отступом, забирая 3-4 тика вместо одного.

Симуляция намеренно ОПТИМИСТИЧНА:
  - исполнение считается по касанию: если цена дошла до уровня, считаем налили;
  - очередь в стакане игнорируется (в реальности при задержке 20 мс мы стоим
    последними и получаем налив последними, то есть в худший момент);
  - проскальзывание при выходе по рынку не моделируется.

Смысл именно в этом: если даже завышенная оценка убыточна, идея закрыта.
Если прибыльна - будем знать, сколько запаса съест реальность.

Правило: на каждом баре выставляем покупку на ref-d и продажу на ref+d,
где ref - закрытие ПРЕДЫДУЩЕГО бара (заглядывания в будущее нет). Позиция
ограничена по модулю; при достижении лимита сторона отключается.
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


def hr(t: str) -> None:
    print(f"\n{'=' * 76}\n{t}\n{'=' * 76}")


def simulate(bars: pd.DataFrame, spec, offset_ticks: float, max_pos: int,
             skew: np.ndarray | None = None) -> dict:
    """Возвращает статистику по исполнениям и итоговый результат в рублях.

    skew - сдвиг обеих котировок в тиках (альфа-надстройка). Положительный
    сдвиг двигает обе цены вверх: покупаем охотнее, продаём неохотнее.
    """
    ref = bars["close"].shift(1).to_numpy()
    lo, hi = bars["low"].to_numpy(), bars["high"].to_numpy()
    close = bars["close"].to_numpy()
    valid = bars["ok"].to_numpy()
    sk = np.zeros(len(bars)) if skew is None else skew

    tick, pv = spec.tick, spec.point_value
    px = float(np.nanmedian(close))         # опорная цена для издержек
    fee = spec.side_cost(px)                # комиссия за одну сторону, руб

    pos, cash, fills, adverse = 0, 0.0, 0, 0.0
    for i in range(1, len(bars)):
        if not valid[i] or np.isnan(ref[i]):
            continue
        buy_px = ref[i] + (sk[i] - offset_ticks) * tick
        sell_px = ref[i] + (sk[i] + offset_ticks) * tick

        if lo[i] <= buy_px and pos < max_pos:
            pos += 1
            cash -= buy_px * pv + fee
            fills += 1
            adverse += (close[i] - buy_px) * pv          # куда ушла цена после налива
        if hi[i] >= sell_px and pos > -max_pos:
            pos -= 1
            cash += sell_px * pv - fee
            fills += 1
            adverse += (sell_px - close[i]) * pv

    cash += pos * close[-1] * pv - abs(pos) * fee        # закрываем остаток
    return {"fills": fills, "pnl": cash,
            "per_fill": cash / fills if fills else np.nan,
            "adverse_per_fill": adverse / fills if fills else np.nan,
            "end_pos": pos}


if __name__ == "__main__":
    asset = "COCOA"
    spec = SPECS[asset]
    b = pd.read_parquet(CACHE / f"{asset}_m1_front.parquet").copy()
    b["min"] = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    b["gap"] = b["begin"].diff().dt.total_seconds() / 60
    b["ok"] = (b["min"] >= LIQ[0]) & (b["min"] < LIQ[1]) & (b["gap"] <= 5)
    b = b.reset_index(drop=True)

    hr(f"{asset}: минуток {len(b):,}, из них торгуемых {int(b['ok'].sum()):,}")
    print(f"Спред 1 тик = {spec.tick_value:.2f} руб, комиссия за сторону "
          f"{spec.side_cost(px):.2f} руб, за круг {spec.cost_rt(px):.2f} руб")
    print(f"Безубыточный отступ: больше {spec.cost_rt(0) / 2 / spec.tick_value:.2f} тика\n")

    print(f"{'отступ':>8} {'лимит поз.':>11} {'исполнений':>12} {'итог, руб':>13} "
          f"{'на исполн.':>12} {'снос цены':>12}")
    print("-" * 74)
    for offset in (1, 2, 3, 5, 8, 12):
        for max_pos in (5, 20):
            r = simulate(b, spec, offset, max_pos)
            if r["fills"] < 100:
                continue
            print(f"{offset:>6} т {max_pos:>11} {r['fills']:>12,} "
                  f"{r['pnl']:>+12,.0f} {r['per_fill']:>+11.2f} "
                  f"{r['adverse_per_fill']:>+11.2f}")

    hr("ЧТО ОЗНАЧАЕТ КОЛОНКА «СНОС ЦЕНЫ»")
    print("Это средний ход цены ПРОТИВ нас сразу после исполнения - плата за то,")
    print("что пассивную заявку наливают в невыгодный момент. Если он превышает")
    print("отступ, никакая ширина котировок не спасёт: чем дальше отступ, тем")
    print("реже исполнение, но тем хуже момент, когда оно случается.")
    print("\nАльфа в такой схеме нужна не для заработка, а чтобы уклоняться")
    print("от сноса: сдвигать котировки в сторону ожидаемого движения.")
