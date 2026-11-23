"""Перелетает ли какао после крупных движений.

Автокорреляция ВСЕХ минутных приращений у нас около нуля - это измерено. Но это
среднее по всему распределению, а хвосты могут вести себя иначе: рынок, где 88%
открытого интереса у физлиц, склонен перелетать на резких движениях.

Две ловушки, из-за которых такие тесты обычно дают ложный результат:

  1. ПРЫЖОК ПО СПРЕДУ. Скачок цены с bid на ask и обратно выглядит как перелёт
     с откатом. Поэтому горизонты берём от 15 минут, где вклад спреда мал.

  2. ПЕРЕОТКРЫТИЕ ИЗВЕСТНОГО. Если крупные движения случаются в основном
     в утреннем слепом окне, мы просто заново найдём сигнал, которым уже
     торгуем. Поэтому выборка разбита по сессиям, и главный интерес -
     окно с ОТКРЫТЫМ ICE, где мы только что измерили эффективность
     (одновременная корреляция с ICE 0.85).

Отрицательный коэффициент означает перелёт с откатом (гасим движение),
положительный - продолжение (идём за движением).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "cache"
COST = {"COCOA": 0.085, "COFFEE": 0.128}     # круг в % от номинала

# Границы летние; зимой ICE сдвигается на час, но окна остаются осмысленными
SESSIONS = {
    "ICE закрыт, утро": (7 * 60, 11 * 60 + 45),
    "ICE открыт": (11 * 60 + 45, 20 * 60 + 30),
    "ICE закрыт, вечер": (20 * 60 + 30, 23 * 60 + 50),
}


def hr(t: str) -> None:
    print(f"\n{'=' * 76}\n{t}\n{'=' * 76}")


def prepare(asset: str) -> pd.DataFrame:
    bars = pd.read_parquet(CACHE / f"{asset}_m1_front.parquet")
    s = bars.set_index("begin")["close"].resample("5min").last().dropna()
    d = s.reset_index().rename(columns={"begin": "ts", "close": "px"})
    d["min"] = d["ts"].dt.hour * 60 + d["ts"].dt.minute
    d["gap"] = d["ts"].diff().dt.total_seconds() / 60
    return d


def window_move(d: pd.DataFrame, bars_back: int) -> pd.Series:
    """Движение за последние bars_back баров, только без разрывов."""
    mv = (d["px"] / d["px"].shift(bars_back) - 1) * 100
    ok = d["gap"].rolling(bars_back).max() <= 10
    return mv.where(ok)


def forward(d: pd.DataFrame, bars_fwd: int) -> pd.Series:
    fw = (d["px"].shift(-bars_fwd) / d["px"] - 1) * 100
    ok = d["gap"].shift(-bars_fwd).rolling(bars_fwd).max() <= 10
    return fw.where(ok.shift(-bars_fwd + 1) if bars_fwd > 1 else True)


if __name__ == "__main__":
    for asset in ("COCOA", "COFFEE"):
        f = CACHE / f"{asset}_m1_front.parquet"
        if not f.exists():
            continue
        d = prepare(asset)
        cost = COST[asset]

        hr(f"{asset}: 5-минуток {len(d):,}, "
           f"{d['ts'].min():%Y-%m-%d} .. {d['ts'].max():%Y-%m-%d}")

        for back_min, fwd_min in ((15, 30), (30, 60), (60, 60)):
            nb, nf = back_min // 5, fwd_min // 5
            d["mv"] = window_move(d, nb)
            d["fw"] = forward(d, nf)
            sd = d["mv"].std()

            print(f"\nДвижение за {back_min} мин -> что было следующие {fwd_min} мин "
                  f"(ст.откл движения {sd:.2f}%)")
            print(f"{'сессия':>20} {'порог':>7} {'случаев':>9} {'corr':>8} {'t':>7} "
                  f"{'заработок':>11} {'после изд.':>12}")
            print("-" * 80)

            for name, (lo, hi) in SESSIONS.items():
                sub = d[(d["min"] >= lo) & (d["min"] < hi)].dropna(subset=["mv", "fw"])
                if len(sub) < 200:
                    continue
                for k in (2, 3):
                    big = sub[sub["mv"].abs() > k * sd]
                    if len(big) < 40:
                        continue
                    c = big["mv"].corr(big["fw"])
                    t = c * np.sqrt((len(big) - 2) / max(1e-12, 1 - c**2))
                    # гасим движение: входим против него
                    g = (-np.sign(big["mv"]) * big["fw"]).mean()
                    print(f"{name:>20} {k:>6}σ {len(big):>9,} {c:>+8.3f} {t:>+7.2f} "
                          f"{g:>+10.4f}% {g - cost:>+11.4f}%")

    hr("КАК ЧИТАТЬ")
    print("Интересна только строка «ICE открыт»: там рынок эффективен, и находка")
    print("была бы НОВЫМ сигналом. Строки с закрытым ICE почти наверняка покажут")
    print("тот же эффект, которым мы уже торгуем, - это не открытие.")
    print("\nЗаработок должен превышать издержки, иначе идея нежизнеспособна")
    print("независимо от статистической значимости.")
