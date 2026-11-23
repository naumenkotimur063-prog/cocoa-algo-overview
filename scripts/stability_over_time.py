"""Ровный ли эффект на протяжении истории или он затухает.

Это единственное, что мы ещё не выжали из имеющихся данных. Выборку целиком
и деление пополам мы смотрели, а вот как менялась сила сигнала по ходу времени -
нет.

Считаем t-статистику связи «утренний дрейф -> движение после 11:00» в скользящем
окне. Три возможных картины:

  РОВНО      - эффект структурный, живёт всё время. Довод за то, что он
               не исчезнет и завтра.
  ЗАТУХАЕТ   - преимущество вычерпывается участниками. Тогда бэктест
               переоценивает будущее, и торопиться надо сильнее.
  РВАНО      - эффект появляется и пропадает. Тогда средняя доходность
               обманчива, и нужен другой размер позиции.

Оговорка: это по-прежнему те же данные, на которых строилась стратегия,
поэтому проверка отвечает не на вопрос «работает ли», а на вопрос
«одинаково ли работало всё это время».
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PROC = ROOT / "data" / "processed"
WINDOW = 120        # дней в скользящем окне
STEP = 20           # шаг сдвига окна

ASSETS = {"COCOA": "какао", "COFFEE": "кофе"}
WATCH = {"SUGR": "сахар", "ORANGE": "сок"}      # не торгуем, но наблюдаем
CACHE = ROOT / "data" / "cache"
ICE_OPEN_HOUR = 11


def daily_from_cache(asset: str) -> pd.DataFrame:
    """Для сахара и сока готовой дневной таблицы нет - строим из 10-минуток."""
    bars = pd.read_parquet(CACHE / f"{asset}_m10.parquet")
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    gm = bars[mins < ICE_OPEN_HOUR * 60].groupby("date")
    gd = bars.groupby("date")
    d = pd.DataFrame({
        "p_open": gm["close"].first(), "p_11": gm["close"].last(),
        "p_close": gd["close"].last(),
    }).dropna()
    d["drift"] = (d["p_11"] / d["p_open"] - 1) * 100
    d["fwd"] = (d["p_close"] / d["p_11"] - 1) * 100
    d = d[(d["drift"].abs() < 25) & (d["fwd"].abs() < 25)]
    return d.reset_index()


def load(asset: str) -> pd.DataFrame:
    f = PROC / f"{asset.lower()}_daily.parquet"
    d = pd.read_parquet(f) if f.exists() else daily_from_cache(asset)
    d["date"] = pd.to_datetime(d["date"])
    return d.sort_values("date").reset_index(drop=True)


def rolling_t(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for end in range(WINDOW, len(d) + 1, STEP):
        w = d.iloc[end - WINDOW:end]
        x, y = w["drift"].to_numpy(), w["fwd"].to_numpy()
        c = np.corrcoef(x, y)[0, 1]
        t = c * np.sqrt((len(x) - 2) / max(1e-12, 1 - c**2))
        rows.append({"конец окна": w["date"].iloc[-1], "corr": c, "t": t})
    return pd.DataFrame(rows)


def sparkline(vals: list[float], lo: float = -6, hi: float = 2) -> str:
    chars = "▁▂▃▄▅▆▇█"
    out = ""
    for v in vals:
        i = int(np.clip((v - lo) / (hi - lo) * (len(chars) - 1), 0, len(chars) - 1))
        out += chars[i]
    return out


if __name__ == "__main__":
    print(f"Скользящее окно {WINDOW} дней, шаг {STEP}.")
    print("Нужна устойчиво ОТРИЦАТЕЛЬНАЯ t: утренний ход гасится.\n")

    for group, title in ((ASSETS, "ТОРГУЕМЫЕ"), (WATCH, "НАБЛЮДАЕМЫЕ (торговать нельзя)")):
        print(f"{'=' * 74}\n{title}\n{'=' * 74}")
        for asset, name in group.items():
            try:
                d = load(asset)
            except FileNotFoundError:
                print(f"{asset}: нет данных\n")
                continue
            r = rolling_t(d)
            if r.empty:
                print(f"{asset}: мало истории\n")
                continue

            neg = (r["t"] < 0).mean() * 100
            sig = (r["t"] < -2).mean() * 100
            first, last = r["t"].iloc[0], r["t"].iloc[-1]
            trend = np.polyfit(range(len(r)), r["t"], 1)[0] * len(r)

            print(f"{name.upper()} ({asset}): окон {len(r)}, "
                  f"{r['конец окна'].min():%Y-%m} .. {r['конец окна'].max():%Y-%m}")
            print(f"  t по окнам: {sparkline(r['t'].tolist())}")
            print(f"  диапазон t: от {r['t'].min():+.2f} до {r['t'].max():+.2f}, "
                  f"медиана {r['t'].median():+.2f}")
            print(f"  окон с отрицательной t: {neg:.0f}%   "
                  f"из них значимых (t < -2): {sig:.0f}%")
            print(f"  начало {first:+.2f} -> конец {last:+.2f}   "
                  f"наклон за всю историю {trend:+.2f}")
            verdict = ("ЗАТУХАЕТ" if trend > 1.5 else
                       "УСИЛИВАЕТСЯ" if trend < -1.5 else "РОВНО")
            print(f"  вердикт: {verdict}\n")

    print("=" * 74)
    print("Наклон около нуля означает, что сила эффекта не менялась системно.")
    print("Положительный наклон (t растёт к нулю) - эффект вычерпывается.")
