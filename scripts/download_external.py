"""Шаг 4б: качаем внешние ряды для расчёта справедливой цены.

  ICE Cocoa (CC=F) - дневки за 2 года и часовики за максимальную доступную глубину
  USD/RUB          - фьючерсы Si с той же Мосбиржи через ISS (торгуемый инструмент,
                     в отличие от справочного курса ЦБ) плюс спот RUB=X как ориентир

Результат: data/raw/ice_cocoa_d1.parquet, ice_cocoa_h1.parquet,
           si_d1.parquet, usdrub_spot_d1.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import iss  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def yahoo(symbol: str, rng: str, interval: str) -> pd.DataFrame:
    r = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
        params={"range": rng, "interval": interval}, headers=UA, timeout=60,
    )
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "ts_utc": pd.to_datetime(res["timestamp"], unit="s", utc=True),
        "open": q["open"], "high": q["high"], "low": q["low"],
        "close": q["close"], "volume": q["volume"],
    }).dropna(subset=["close"])
    # всё приводим к МСК, чтобы стыковалось с данными Мосбиржи
    df["ts_msk"] = df["ts_utc"].dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    return df.reset_index(drop=True)


def si_continuous() -> pd.DataFrame:
    """Непрерывный ряд фьючерса Si: на каждый день берём самый ликвидный контракт."""
    live = iss.live_contracts("Si")["SECID"].tolist()
    # добираем истёкшие: Si торгуется каждый квартал (H, M, U, Z)
    candidates = set(live)
    for y in "456 7".replace(" ", ""):
        for m in "HMUZ":
            candidates.add(f"Si{m}{y}")

    frames = []
    for secid in sorted(candidates):
        d1 = iss.candles(secid, "2024-09-01", "2027-12-31", iss.D1)
        if not d1.empty:
            frames.append(d1)
    df = pd.concat(frames, ignore_index=True)

    df["date"] = df["begin"].dt.normalize()
    idx = df.groupby("date")["volume"].idxmax()
    front = df.loc[idx].sort_values("date").reset_index(drop=True)
    # Si котируется в пунктах: 1 пункт = 0.001 рубля за доллар
    front["usdrub"] = front["close"] / 1000.0
    return front[["date", "secid", "usdrub", "volume"]]


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)

    print("ICE Cocoa (CC=F), дневки...")
    cc_d = yahoo("CC=F", "2y", "1d")
    cc_d.to_parquet(RAW / "ice_cocoa_d1.parquet", index=False)
    print(f"  {len(cc_d)} дней, {cc_d['ts_msk'].min():%Y-%m-%d}"
          f"..{cc_d['ts_msk'].max():%Y-%m-%d}")

    print("ICE Cocoa (CC=F), часовики...")
    cc_h = yahoo("CC=F", "730d", "1h")
    cc_h.to_parquet(RAW / "ice_cocoa_h1.parquet", index=False)
    print(f"  {len(cc_h)} часов, {cc_h['ts_msk'].min():%Y-%m-%d}"
          f"..{cc_h['ts_msk'].max():%Y-%m-%d}")
    hours = sorted(cc_h["ts_msk"].dt.hour.unique())
    print(f"  часы торгов ICE в МСК: {hours[0]}:00 .. {hours[-1]}:00")

    print("USD/RUB через фьючерсы Si (ISS)...")
    si = si_continuous()
    si.to_parquet(RAW / "si_d1.parquet", index=False)
    print(f"  {len(si)} дней, {si['date'].min():%Y-%m-%d}..{si['date'].max():%Y-%m-%d}, "
          f"последний курс {si['usdrub'].iloc[-1]:.2f}")

    print("USD/RUB спот (RUB=X) для сверки...")
    fx = yahoo("RUB=X", "2y", "1d")
    fx.to_parquet(RAW / "usdrub_spot_d1.parquet", index=False)
    print(f"  {len(fx)} дней, последний {fx['close'].iloc[-1]:.2f}")

    print("\nГотово.")
