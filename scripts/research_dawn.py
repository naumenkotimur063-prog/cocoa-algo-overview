"""Исследование улучшений РАССВЕТА (17.09.2026).

Гипотезы:
  Р1  выход на закрытии ICE (13:30 NY), а не на закрытии сессии
  Р2  вход в 11:45 при открытии ICE (дрейф до 11:44), а не в 11:00
  Р3  доходность по силе сигнала |z| - есть ли смысл в размере по z
  Р4  гибрид: среднее утреннего и вечернего z

Защита от подгонки: вариант засчитывается, только если лучше базы в ОБЕИХ
половинах выборки. Всё - при пороге 0.75 и окне 60, как в боевом правиле.

    python scripts/research_dawn.py
"""

from __future__ import annotations

import sys
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.specs import SPECS  # noqa: E402

NY, MSK = ZoneInfo("America/New_York"), ZoneInfo("Europe/Moscow")
THR, LB = 0.75, 60


def ice_min(d, hh, mm):
    t = datetime.combine(d, time(hh, mm), tzinfo=NY).astimezone(MSK)
    return t.hour * 60 + t.minute


def table(asset: str) -> pd.DataFrame:
    b = pd.read_parquet(ROOT / "data" / "cache" / f"{asset}_m1_front.parquet")
    b = b.sort_values("begin").reset_index(drop=True)
    b["d"] = b["begin"].dt.normalize()
    m = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    days = b["d"].dt.date
    close_ice = days.map({x: ice_min(x, 13, 30) for x in days.unique()})

    def last(mask):
        return b[mask].groupby("d")["close"].last()

    d = pd.DataFrame({
        "sec": b[(m >= 420) & (m < 660)].groupby("d")["secid"].last(),
        "p0700": b[m >= 420].groupby("d")["close"].first(),
        "p11": last((m >= 420) & (m < 660)),
        "p1145": last((m >= 420) & (m < 705)),
        "p_ice": last(m < close_ice),
        "sec_ice": b[m < close_ice].groupby("d")["secid"].last(),
        "p14": last(m < 840),
        "p_close": b.groupby("d")["close"].last(),
    }).dropna()
    same = d["sec_ice"].shift(1) == d["sec"]
    d["drift_m"] = (d["p11"] / d["p0700"] - 1) * 100
    d["drift_m1145"] = (d["p1145"] / d["p0700"] - 1) * 100
    d["drift_e"] = ((d["p11"] / d["p_ice"].shift(1) - 1) * 100).where(same)

    def z(col):
        past = d[col].shift(1)
        return (d[col] - past.rolling(LB, 20).mean()) / past.rolling(LB, 20).std()

    d["z_m"], d["z_m1145"], d["z_e"] = z("drift_m"), z("drift_m1145"), z("drift_e")
    d["z_h"] = (d["z_m"] + d["z_e"]) / 2
    return d.dropna(subset=["z_m"])


def run(d, zcol, entry, exit_, cost, thr=THR):
    x = d.dropna(subset=[zcol, entry, exit_])
    side = np.where(x[zcol] > thr, -1, np.where(x[zcol] < -thr, 1, 0))
    r = pd.Series(side * (x[exit_] / x[entry] - 1) * 100 - np.abs(side) * cost, index=x.index)
    return r


def summary(r):
    tr = r[r != 0]
    k = len(r) // 2
    t = tr.mean() / (tr.std() / np.sqrt(len(tr))) if len(tr) > 2 else np.nan
    return dict(n=len(tr), tot=r.sum(), sh=r.mean() / r.std() * np.sqrt(252),
                h1=r.iloc[:k].sum(), h2=r.iloc[k:].sum(), t=t)


def line(name, s, base=None):
    ok = ""
    if base is not None:
        ok = "  ✓ лучше в обеих половинах" if (s["h1"] > base["h1"] and s["h2"] > base["h2"]) else ""
    print(f"{name:>38} {s['n']:>6} {s['tot']:>+8.1f}% {s['sh']:>6.2f} {s['t']:>+6.2f} "
          f"{s['h1']:>+8.1f}% {s['h2']:>+8.1f}%{ok}")


if __name__ == "__main__":
    for asset in ("COCOA", "COFFEE"):
        spec = SPECS[asset]
        d = table(asset)
        cost = spec.cost_pct(float(d["p_close"].iloc[-1]))
        print(f"\n{'=' * 100}\n{asset}: дней {len(d)}, издержки {cost:.4f}%\n{'=' * 100}")
        print(f"{'вариант':>38} {'сделок':>6} {'итог':>9} {'Sharpe':>6} {'t':>6} "
              f"{'1-я пол.':>9} {'2-я пол.':>9}")
        for zc, lbl in (("z_m", "утро"), ("z_e", "с вечера")):
            print(f"-- сигнал: {lbl}")
            base = summary(run(d, zc, "p11", "p_close", cost))
            line("БАЗА: вход 11:00, выход закрытие", base)
            line("Р1: выход на закрытии ICE", summary(run(d, zc, "p11", "p_ice", cost)), base)
            line("    выход в 14:00", summary(run(d, zc, "p11", "p14", cost)), base)
        base = summary(run(d, "z_m", "p11", "p_close", cost))
        print("-- Р2: вход при открытии ICE")
        line("дрейф до 11:44, вход 11:45", summary(run(d, "z_m1145", "p1145", "p_close", cost)), base)
        line("сигнал 11:00, вход 11:45", summary(run(d, "z_m", "p1145", "p_close", cost)), base)
        print("-- Р4: гибрид (z утра + z вечера) / 2")
        line("гибрид, выход закрытие", summary(run(d, "z_h", "p11", "p_close", cost)), base)

        print("-- Р3: доходность сделки по силе сигнала (утро), % на сделку")
        x = d.copy()
        x["side"] = np.where(x["z_m"] > 0, -1, 1)
        x["ret"] = x["side"] * (x["p_close"] / x["p11"] - 1) * 100 - cost
        x["az"] = x["z_m"].abs()
        k = len(x) // 2
        for lo, hi in ((0.75, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 99)):
            s = x[(x["az"] > lo) & (x["az"] <= hi)]
            s1, s2 = s[s.index <= x.index[k]], s[s.index > x.index[k]]
            print(f"{f'|z| {lo}..{hi if hi < 99 else 'max'}':>38} {len(s):>6} "
                  f"средняя {s['ret'].mean():+.3f}%   1-я пол. {s1['ret'].mean():+.3f}% ({len(s1)})   "
                  f"2-я пол. {s2['ret'].mean():+.3f}% ({len(s2)})")
