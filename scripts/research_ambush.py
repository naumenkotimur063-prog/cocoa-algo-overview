"""Исследование улучшений ЗАСАДЫ (17.09.2026).

Гипотезы (на бэктесте, обе стороны, прибыль без общего тренда):
  З1  фильтр режима: движение цены за прошлый час перед постановкой заявки
  З2  время суток налива
  З3  удержание 30/60/90/120 минут
  З4  выход при возврате к исходной цене, не позже 60 минут

Каждое улучшение засчитывается, только если оно есть в ОБЕИХ половинах.
Гипотеза З5 (очередь) проверяется на живых теневых журналах отдельно.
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

_s = importlib.util.spec_from_file_location("pm", ROOT / "scripts" / "ambush_postmortem.py")
pm = importlib.util.module_from_spec(_s)
pm.__name__ = "pm"
_s.loader.exec_module(pm)


def halves(df, col="ret"):
    k = df["date"].sort_values().iloc[len(df) // 2]
    a, b = df[df["date"] < k][col], df[df["date"] >= k][col]
    return a.mean(), b.mean(), len(a), len(b)


if __name__ == "__main__":
    spec = SPECS["COCOA"]
    b = pm.load("COCOA", 1)
    cl, hi, lo = b["close"].to_numpy(), b["high"].to_numpy(), b["low"].to_numpy()
    okv = b["ok"].to_numpy()
    n = len(b)
    cost = spec.cost_pct(float(cl[-1]), True, True)

    def drift(h):
        idx = np.arange(n - h)
        el = okv[idx] & okv[idx + h]
        return np.mean(cl[idx + h][el] / cl[idx][el] - 1) * 100

    drifts = {h: drift(h) for h in (30, 60, 90, 120)}
    rows = []
    for side in (-1, 1):
        f = pm.fills(b, spec, 1, side=side)
        f["side"] = side
        rows.append(f)
    a = pd.concat(rows, ignore_index=True)
    a["date"] = pd.to_datetime(a["date"])
    i, j = a["i"].to_numpy(), a["j"].to_numpy()
    side, lim, ref = a["side"].to_numpy(), a["limit"].to_numpy(), a["ref"].to_numpy()

    a["ret"] = side * (a["px_exit"] - lim) / lim * 100 - side * drifts[60] - cost
    base1, base2, n1, n2 = halves(a)
    print(f"наливов {len(a)}, издержки круга {cost:.4f}%")
    print(f"БАЗА: 60 минут, чистая на сделку {a['ret'].mean():+.3f}%  "
          f"(1-я пол. {base1:+.3f}%, 2-я пол. {base2:+.3f}%)")

    # --- З1: движение за прошлый час перед постановкой ---
    back = np.clip(i - 60, 0, None)
    a["move60"] = np.abs(cl[i] / cl[back] - 1) * 100
    rv = pd.Series(np.log(cl)).diff().rolling(60).std().to_numpy() * 100
    a["rv60"] = rv[i]
    print("\nЗ1. Движение за прошлый час (|% изменения|) перед постановкой, квинтили")
    print(f"{'квинтиль':>10} {'|движ|':>14} {'сделок':>7} {'чистая':>9} {'1-я пол.':>9} {'2-я пол.':>9}")
    a["q_move"] = pd.qcut(a["move60"], 5, labels=False)
    for q in range(5):
        s = a[a["q_move"] == q]
        h1, h2, _, _ = halves(s)
        print(f"{q + 1:>10} {s['move60'].min():>6.2f}-{s['move60'].max():<6.2f} {len(s):>7} "
              f"{s['ret'].mean():>+8.3f}% {h1:>+8.3f}% {h2:>+8.3f}%")
    print("   то же по реализованной волатильности минуток за час:")
    a["q_rv"] = pd.qcut(a["rv60"], 5, labels=False)
    for q in range(5):
        s = a[a["q_rv"] == q]
        h1, h2, _, _ = halves(s)
        print(f"{q + 1:>10} {s['rv60'].min():>6.3f}-{s['rv60'].max():<6.3f} {len(s):>7} "
              f"{s['ret'].mean():>+8.3f}% {h1:>+8.3f}% {h2:>+8.3f}%")

    # --- З2: время суток налива ---
    print("\nЗ2. Час налива")
    a["hour"] = b["begin"].to_numpy()[j].astype("datetime64[h]").astype(int) % 24
    for h, s in a.groupby("hour"):
        h1, h2, c1, c2 = halves(s)
        mark = "  ✓" if h1 > 0 and h2 > 0 else ("  ✗" if h1 < 0 and h2 < 0 else "")
        print(f"{h:>7}:00 {len(s):>7} {s['ret'].mean():>+8.3f}% {h1:>+8.3f}% {h2:>+8.3f}%{mark}")

    # --- З3: удержание ---
    print("\nЗ3. Удержание после налива")
    for h in (30, 60, 90, 120):
        e = np.minimum(j + h, n - 1)
        a[f"r{h}"] = side * (cl[e] - lim) / lim * 100 - side * drifts[h] - cost
        h1, h2, _, _ = halves(a, f"r{h}")
        print(f"{h:>7} мин {a[f'r{h}'].mean():>+8.3f}% {h1:>+8.3f}% {h2:>+8.3f}%")

    # --- З4: выход при возврате к исходной цене ---
    print("\nЗ4. Выход, когда цена вернулась к цене ДО отклонения (не позже 60 мин)")
    out = np.empty(len(a))
    for k in range(len(a)):
        exit_px = cl[min(j[k] + 60, n - 1)]
        for t in range(j[k] + 1, min(j[k] + 61, n)):
            if (side[k] < 0 and lo[t] <= ref[k]) or (side[k] > 0 and hi[t] >= ref[k]):
                exit_px = ref[k]
                break
        out[k] = side[k] * (exit_px - lim[k]) / lim[k] * 100 - side[k] * drifts[60] - cost
    a["r_ref"] = out
    h1, h2, _, _ = halves(a, "r_ref")
    print(f"{'возврат к ref':>11} {a['r_ref'].mean():>+8.3f}% {h1:>+8.3f}% {h2:>+8.3f}%   "
          f"(цель достигнута в {np.mean(out > -cost + 0.3) * 100:.0f}% сделок, грубо)")
