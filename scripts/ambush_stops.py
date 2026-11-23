"""Нужны ли ЗАСАДЕ стоп-лосс и тейк-профит.

Сейчас выход один - по времени, ровно через HOLD_MIN после налива. Замеренные
+0.191% на сделку относятся именно к такому выходу. Стоп или тейк меняют
распределение целиком, поэтому переносить прежнюю цифру на них нельзя.

ГЛАВНАЯ ЛОВУШКА. Стоп и тейк зависят от ПУТИ цены внутри бара, а бар пути
не содержит. Если за минуту цена сходила и вверх и вниз, мы не знаем, что было
раньше. Это ровно та же дыра, на которой мы уже один раз обожглись с
допущением о наливе.

Поэтому здесь принято ЯВНОЕ консервативное допущение: если в одну минуту
задеты и стоп и тейк, считаем, что сработал СТОП. Так оценка занижает
результат, а не завышает.

Второе допущение: стоп и тейк исполняются по своей цене без проскальзывания.
Для стопа это оптимистично - в реальности он рыночный и проскальзывает.
Значит настоящий результат со стопом будет ХУЖЕ показанного здесь.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.specs import SPECS  # noqa: E402

_spec = importlib.util.spec_from_file_location("pm", ROOT / "scripts" / "ambush_postmortem.py")
pm = importlib.util.module_from_spec(_spec)
pm.__name__ = "pm"
_spec.loader.exec_module(pm)

HOLD = pm.HOLD_MIN


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def outcomes(b: pd.DataFrame, f: pd.DataFrame, stop_pct: float | None,
             take_pct: float | None) -> np.ndarray:
    """Доходность каждой сделки в % при заданных стопе и тейке.

    side=-1 (продажа): прибыль при падении цены. Стоп выше входа, тейк ниже.
    """
    hi, lo, cl = b["high"].to_numpy(), b["low"].to_numpy(), b["close"].to_numpy()
    n = len(b)
    out = []
    for lim, j in zip(f["limit"].to_numpy(), f["j"].to_numpy()):
        stop_px = lim * (1 + stop_pct / 100) if stop_pct else None
        take_px = lim * (1 - take_pct / 100) if take_pct else None
        end = min(j + HOLD, n - 1)
        exit_px = cl[end]
        for k in range(j, end + 1):
            # СНАЧАЛА стоп: если в эту минуту задеты оба, считаем худший исход
            if stop_px is not None and hi[k] >= stop_px:
                exit_px = stop_px
                break
            if take_px is not None and lo[k] <= take_px:
                exit_px = take_px
                break
        out.append((lim - exit_px) / lim * 100)
    return np.array(out)


def stat(x: np.ndarray) -> tuple[float, float]:
    return x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


if __name__ == "__main__":
    spec = SPECS["COCOA"]
    b = pm.load("COCOA", 1)
    f = pm.fills(b, spec, 1, side=-1)
    px_last = float(b["close"].iloc[-1])
    cost = spec.cost_pct(px_last, True, True)

    # безусловный дрейф за то же удержание - его вычитаем, чтобы не выдать
    # общее падение какао за качество стратегии
    okv = b["ok"].to_numpy()
    cl = b["close"].to_numpy()
    idx = np.arange(len(b) - HOLD)
    elig = okv[idx] & okv[idx + HOLD]
    drift = np.mean(cl[idx + HOLD][elig] / cl[idx][elig] - 1) * 100

    base = outcomes(b, f, None, None)
    base_adj = base + drift

    hr(f"1. РАСПРЕДЕЛЕНИЕ ИСХОДОВ БЕЗ СТОПА И ТЕЙКА ({len(f)} сделок)")
    q = np.percentile(base_adj, [1, 5, 25, 50, 75, 95, 99])
    print(f"среднее {base_adj.mean():+.3f}%   ст.откл {base_adj.std(ddof=1):.3f}%   "
          f"издержки круга {cost:.4f}%")
    print(f"{'перцентиль':>12} " + "".join(f"{p:>9}%" for p in [1, 5, 25, 50, 75, 95, 99]))
    print(f"{'доходность':>12} " + "".join(f"{v:>+9.3f}" for v in q))
    print(f"\nхудшая сделка {base_adj.min():+.3f}%   лучшая {base_adj.max():+.3f}%")
    print(f"прибыльных {(base_adj > cost).mean() * 100:.1f}%")

    hr("2. ОТКУДА БЕРЁТСЯ ПРИБЫЛЬ: вклад хвостов")
    srt = np.sort(base_adj)
    tot = base_adj.sum()
    for k in (1, 5, 10, 25):
        top = srt[-int(len(srt) * k / 100):].sum()
        print(f"лучшие {k:>2}% сделок дают {top / tot * 100:>6.1f}% всей прибыли")
    print("\nЕсли хвост даёт непропорционально много, тейк-профит его срежет")
    print("и стратегия развалится - это главный довод против тейка.")

    hr("3. ТЕЙК-ПРОФИТ: выход при достижении цели")
    print(f"{'цель':>8} {'сред.':>10} {'t':>8} {'чистая':>10} {'winrate':>9}")
    print("-" * 50)
    m, t = stat(base_adj)
    print(f"{'нет':>8} {m:>+9.3f}% {t:>+8.2f} {m - cost:>+9.3f}% "
          f"{(base_adj > cost).mean() * 100:>8.1f}%")
    for take in (0.2, 0.3, 0.5, 0.8, 1.2):
        r = outcomes(b, f, None, take) + drift
        m, t = stat(r)
        print(f"{take:>7.1f}% {m:>+9.3f}% {t:>+8.2f} {m - cost:>+9.3f}% "
              f"{(r > cost).mean() * 100:>8.1f}%")

    hr("4. СТОП-ЛОСС: выход при движении против нас")
    print("Допущение консервативное: при одновременном касании срабатывает стоп.")
    print("Проскальзывание НЕ учтено, значит реальность будет хуже.\n")
    print(f"{'стоп':>8} {'сред.':>10} {'t':>8} {'чистая':>10} {'winrate':>9}")
    print("-" * 50)
    m, t = stat(base_adj)
    print(f"{'нет':>8} {m:>+9.3f}% {t:>+8.2f} {m - cost:>+9.3f}% "
          f"{(base_adj > cost).mean() * 100:>8.1f}%")
    for stop in (0.3, 0.5, 0.8, 1.2, 2.0):
        r = outcomes(b, f, stop, None) + drift
        m, t = stat(r)
        print(f"{stop:>7.1f}% {m:>+9.3f}% {t:>+8.2f} {m - cost:>+9.3f}% "
              f"{(r > cost).mean() * 100:>8.1f}%")

    hr("5. ХВОСТОВОЙ РИСК: насколько плох худший случай")
    worst = np.sort(base_adj)[:10]
    pv = spec.notional(px_last)
    print(f"десять худших сделок, % и рублей на контракт при цене {px_last:.1f}:")
    print("  " + "  ".join(f"{w:+.2f}%" for w in worst))
    print("  " + "  ".join(f"{w / 100 * pv:+.0f}₽" for w in worst))
    print(f"\nГО на контракт {spec.margin:,.0f} руб. Худшая сделка "
          f"{abs(worst[0]) / 100 * pv:,.0f} руб = "
          f"{abs(worst[0]) / 100 * pv / spec.margin * 100:.0f}% ГО.")
