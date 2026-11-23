"""Широкий поиск альфа-сигнала на горизонтах, где планка достижима.

Требуемая корреляция падает с горизонтом, потому что издержки фиксированы,
а размах хода растёт как корень из времени:

    5 мин  -> нужна ρ 0.336   (недостижимо)
   60 мин  -> нужна ρ 0.103
  240 мин  -> нужна ρ 0.051   <- сюда мы ни разу не заглядывали
  до конца дня -> нужна ρ 0.034, и наш утренний сигнал даёт 0.10

Поэтому проверяем горизонты 60 и 240 минут, а не минутные. И проверяем много
признаков сразу, а не по одному: перебор гипотез поштучно ведёт к тому, что
рано или поздно что-то «найдётся» случайно.

Две обязательные поправки, без которых результат будет ложным:

  ПЕРЕКРЫТИЕ ОКОН. Доходности за 240 минут, посчитанные каждые 5 минут,
  перекрываются на 98%. Наивная t-статистика завышена в разы. Считаем
  по НЕперекрывающимся выборкам.

  МНОЖЕСТВЕННОСТЬ. При 20 признаках на двух горизонтах один-два «значимых»
  результата появятся случайно. Поэтому сравниваем не отдельную t, а МАКСИМУМ
  |t| по всем признакам с распределением такого максимума при перемешанных
  данных. Это честный порог для всей серии сразу.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CACHE = ROOT / "data" / "cache"
COST = 0.085
LIQ = (11 * 60 + 45, 20 * 60 + 30)
N_PERM = 2000


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def build() -> pd.DataFrame:
    b = pd.read_parquet(CACHE / "COCOA_m1_front.parquet").set_index("begin")
    d = pd.DataFrame({"px": b["close"].resample("5min").last(),
                      "hi": b["high"].resample("5min").max(),
                      "lo": b["low"].resample("5min").min(),
                      "vol": b["volume"].resample("5min").sum()}).dropna().reset_index()
    d = d.rename(columns={"begin": "ts"})
    d["min"] = d["ts"].dt.hour * 60 + d["ts"].dt.minute
    d["gap"] = d["ts"].diff().dt.total_seconds() / 60
    d["ret"] = d["px"].pct_change() * 100

    # ---- признаки: всё считается ТОЛЬКО по прошлым данным ----
    for n, lbl in ((3, "15м"), (6, "30м"), (12, "60м"), (24, "120м"), (48, "240м")):
        d[f"mom_{lbl}"] = (d["px"] / d["px"].shift(n) - 1) * 100

    d["vol_ratio"] = d["vol"].rolling(12).sum() / d["vol"].rolling(144).sum() * 12
    d["rv_ratio"] = (d["ret"].rolling(12).std()
                     / d["ret"].rolling(144).std())
    rng_hi, rng_lo = d["hi"].rolling(48).max(), d["lo"].rolling(48).min()
    d["range_pos"] = (d["px"] - rng_lo) / (rng_hi - rng_lo) - 0.5
    d["range_width"] = (rng_hi / rng_lo - 1) * 100
    d["from_open"] = (d["px"] / d.groupby(d["ts"].dt.date)["px"]
                      .transform("first") - 1) * 100
    d["hour"] = d["ts"].dt.hour
    d["accel"] = d["mom_30м"] - d["mom_60м"] / 2          # ускорение движения
    d["vol_x_mom"] = d["vol_ratio"] * np.sign(d["mom_30м"])
    d["streak"] = np.sign(d["ret"]).rolling(6).sum()      # односторонность баров

    ice_f = CACHE / "ice_cc_m5_180d.parquet"
    if ice_f.exists():
        ice = pd.read_parquet(ice_f)
        d = d.merge(ice, on="ts", how="left")
        for n, lbl in ((3, "15м"), (12, "60м")):
            d[f"ice_mom_{lbl}"] = (d["ice"] / d["ice"].shift(n) - 1) * 100
    return d


FEATURES = ["mom_15м", "mom_30м", "mom_60м", "mom_120м", "mom_240м",
            "vol_ratio", "rv_ratio", "range_pos", "range_width", "from_open",
            "hour", "accel", "vol_x_mom", "streak", "ice_mom_15м", "ice_mom_60м"]


def forward(d: pd.DataFrame, n: int) -> pd.Series:
    fwd = (d["px"].shift(-n) / d["px"] - 1) * 100
    ok = d["gap"].shift(-n).rolling(n).max().le(10)
    return fwd.where(ok.fillna(False))


if __name__ == "__main__":
    d = build()
    liq = d[(d["min"] >= LIQ[0]) & (d["min"] < LIQ[1])].reset_index(drop=True)
    feats = [f for f in FEATURES if f in liq.columns and liq[f].notna().sum() > 500]

    hr("ШИРОКИЙ ПОИСК: 16 признаков x 2 горизонта")
    print(f"Баров в ликвидные часы: {len(liq):,}")
    print(f"Признаков: {len(feats)}")

    rng = np.random.default_rng(20260910)
    for n, lbl, need in ((12, "60 мин", 0.103), (48, "240 мин", 0.051)):
        liq["fwd"] = forward(liq, n)
        hr(f"ГОРИЗОНТ {lbl} — для окупаемости нужна |ρ| > {need}")
        print(f"{'признак':>14} {'ρ':>8} {'t (неперекр.)':>15} {'набл.':>8} "
              f"{'хватает?':>10}")
        print("-" * 62)

        results, tstats = [], []
        for f in feats:
            # неперекрывающиеся наблюдения: берём каждое n-е
            s = liq[[f, "fwd"]].dropna().iloc[::n]
            if len(s) < 60:
                continue
            c = s[f].corr(s["fwd"])
            t = c * np.sqrt((len(s) - 2) / max(1e-12, 1 - c**2))
            results.append((f, c, t, len(s)))
            tstats.append(abs(t))
            ok = "ДА" if abs(c) > need else "нет"
            print(f"{f:>14} {c:>+8.3f} {t:>+15.2f} {len(s):>8} {ok:>10}")

        if not results:
            continue
        obs_max = max(tstats)

        # распределение МАКСИМУМА |t| при перемешанных данных
        base = liq[["fwd"] + feats].dropna().iloc[::n]
        y = base["fwd"].to_numpy()
        maxes = []
        for _ in range(N_PERM):
            yp = rng.permutation(y)
            mx = 0.0
            for f in feats:
                x = base[f].to_numpy()
                c = np.corrcoef(x, yp)[0, 1]
                mx = max(mx, abs(c) * np.sqrt((len(x) - 2) / max(1e-12, 1 - c**2)))
            maxes.append(mx)
        maxes = np.array(maxes)
        p = (maxes >= obs_max).mean()

        print(f"\nМаксимальная |t| среди всех признаков: {obs_max:.2f}")
        print(f"При перемешанных данных такая же или больше: {p * 100:.1f}% случаев")
        print(f"Порог 5% на всю серию: |t| > {np.percentile(maxes, 95):.2f}")
        print("ВЫВОД: " + ("есть признак, не объяснимый случайностью"
                           if p < 0.05 else
                           "ни один признак не выделяется на фоне случайного шума"))
