"""Работает ли наш сигнал на других фьючерсах - и там ли, где должен.

Это не просто расширение выборки, а проверка ОБЪЯСНЕНИЯ. Мы утверждаем, что
эффект возникает из-за разрыва в часах: Мосбиржа торгует с 07:00, а ICE
открывается в 11:00 МСК, и в этом окне цену двигает только российская розница
без внешнего ориентира.

Если объяснение верное, эффект обязан вести себя избирательно:

  ОСНОВНАЯ ГРУППА - товары ICE с ограниченными часами (какао, кофе, сахар,
  апельсиновый сок). Слепое окно есть, эффект ожидаем.

  КОНТРОЛЬНАЯ ГРУППА - золото, серебро, нефть, газ, валюты, российские индексы
  и акции. Базовый актив торгуется почти круглосуточно либо он российский,
  слепого окна нет, эффекта быть не должно.

Если эффект найдётся ВЕЗДЕ - объяснение неверно, мы ловим что-то другое
(например, общий внутридневной откат), и переносить правило на новые
инструменты нельзя без пересмотра логики.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import iss  # noqa: E402

PROC = ROOT / "data" / "processed"
CACHE = ROOT / "data" / "cache"        # общий кэш баров с softs_correlation.py
MONTH_CODES = "FGHJKMNQUVXZ"
START, END = "2024-09-01", "2027-12-31"
ICE_OPEN_HOUR = 11

MAIN = {
    "COCOA": "какао (ICE US)",
    "COFFEE": "кофе (ICE US)",
    "SUGR": "сахар (ICE US)",
    "ORANGE": "апельсиновый сок (ICE US)",
}
CONTROL = {
    "GOLD": "золото (круглосуточно)",
    "SILV": "серебро (круглосуточно)",
    "BR": "нефть Brent (круглосуточно)",
    "NG": "газ (круглосуточно)",
    "Si": "доллар (российский)",
    "CNY": "юань (российский)",
    "MIX": "индекс МосБиржи (российский)",
    "SBRF": "Сбербанк (российский)",
    "NASD": "индекс Nasdaq (фьючерс кругл.)",
}


def contract_codes(asset: str) -> list[str]:
    """Все контракты по базовому активу, включая истёкшие.

    Префикс тикера берём из живых контрактов (COCOA -> CC, COFFEE -> CF и т.д.),
    затем перебираем месяцы и годы и оставляем те, где были сделки.
    """
    live = iss.live_contracts(asset)
    if live.empty:
        return []
    prefix = live["SECID"].iloc[0][:-2]

    found = []
    for y in "4567":
        for m in MONTH_CODES:
            secid = f"{prefix}{m}{y}"
            if not iss.candles(secid, START, END, iss.D1).empty:
                found.append(secid)
    return found


def front_bars(asset: str) -> pd.DataFrame:
    """Непрерывный ряд 10-минуток фронтального контракта (с кэшем)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / f"{asset}_m10.parquet"
    if cached.exists():
        return pd.read_parquet(cached)

    frames = []
    for secid in contract_codes(asset):
        df = iss.candles(secid, START, END, iss.M10)
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()

    bars = pd.concat(frames, ignore_index=True)
    bars["date"] = bars["begin"].dt.normalize()
    daily = bars.groupby(["date", "secid"], as_index=False)["volume"].sum()
    front = daily.loc[daily.groupby("date")["volume"].idxmax(), ["date", "secid"]]
    bars = bars.merge(front, on=["date", "secid"]).sort_values("begin")
    bars.to_parquet(cached, index=False)
    return bars


def measure(bars: pd.DataFrame) -> dict:
    """Предсказывает ли утренний дрейф движение после открытия ICE.

    Точка отсечения - СТРОГО до 11:00. На 10-минутках бар с началом 11:00
    закрывается в 11:09, то есть содержит девять минут ПОСЛЕ открытия ICE,
    в которые схождение уже началось. Включение этих минут в сигнал меняло
    результат по какао с +36% на -5%: мы измеряли часть того самого движения,
    которое собирались ловить.
    """
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    morning = bars[mins < ICE_OPEN_HOUR * 60]

    gm, gd = morning.groupby("date"), bars.groupby("date")
    d = pd.DataFrame({
        "p_open": gm["close"].first(),
        "p_11": gm["close"].last(),
        "p_close": gd["close"].last(),
        "vol_morning": gm["volume"].sum(),
        "vol_day": gd["volume"].sum(),
    }).dropna()

    d["drift"] = (d["p_11"] / d["p_open"] - 1) * 100
    d["fwd"] = (d["p_close"] / d["p_11"] - 1) * 100
    d = d[(d["drift"].abs() < 25) & (d["fwd"].abs() < 25)]   # отсечь битые бары
    if len(d) < 100:
        return {"дней": len(d)}

    c = d["drift"].corr(d["fwd"])
    t = c * np.sqrt((len(d) - 2) / max(1e-12, 1 - c**2))
    return {
        "дней": len(d),
        "corr": c,
        "t": t,
        "доля_утра": d["vol_morning"].sum() / d["vol_day"].sum() * 100,
        "дрейф_ст": d["drift"].std(),
    }


def report(group: dict[str, str], title: str) -> pd.DataFrame:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")
    print(f"{'актив':>8} {'дней':>6} {'corr':>8} {'t':>8} {'вердикт':>12} "
          f"{'объём утра':>12} {'ст.откл дрейфа':>15}")
    print("-" * 78)

    rows = []
    for code, name in group.items():
        bars = front_bars(code)
        if bars.empty:
            print(f"{code:>8}   нет данных")
            continue
        r = measure(bars)
        if "corr" not in r:
            print(f"{code:>8} {r['дней']:>6}   мало дней")
            continue
        verdict = "ЕСТЬ" if r["t"] < -2 else ("обратный" if r["t"] > 2 else "нет")
        print(f"{code:>8} {r['дней']:>6} {r['corr']:>+8.3f} {r['t']:>+8.2f} "
              f"{verdict:>12} {r['доля_утра']:>11.1f}% {r['дрейф_ст']:>14.2f}%")
        rows.append({"актив": code, "название": name, **r})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Сигнал: утренний дрейф до 11:00 против движения 11:00 -> закрытие.")
    print("Нужна ОТРИЦАТЕЛЬНАЯ корреляция: утренний ход гасится после открытия ICE.")

    main = report(MAIN, "ОСНОВНАЯ ГРУППА: товары ICE, слепое окно есть - эффект ожидаем")
    ctrl = report(CONTROL, "КОНТРОЛЬНАЯ ГРУППА: слепого окна нет - эффекта быть не должно")

    print(f"\n{'=' * 78}\nИТОГ\n{'=' * 78}")
    for df, label in ((main, "основная"), (ctrl, "контрольная")):
        if df.empty:
            continue
        hits = (df["t"] < -2).sum()
        print(f"{label:>12} группа: эффект найден на {hits} из {len(df)} инструментов "
              f"(медианная t = {df['t'].median():+.2f})")

    out = pd.concat([main.assign(группа="основная"), ctrl.assign(группа="контрольная")])
    PROC.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROC / "cross_instrument.csv", index=False, encoding="utf-8-sig")
    print(f"\nсохранено -> {PROC / 'cross_instrument.csv'}")
