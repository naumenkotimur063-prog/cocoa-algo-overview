"""Минутки фронтальных контрактов других инструментов FORTS (20.09.2026).

Нужны, чтобы проверить механизм "гасим всплеск, пока ведущая биржа закрыта"
не на одном какао. Берём:
  SUGAR, ORANGE - сахар-сырец и апельсиновый сок, ведущая биржа ICE, те же
                  часы, что у какао и кофе;
  GOLD          - ведущая биржа COMEX работает почти круглосуточно, отдельного
                  "тихого" окна нет - контроль на механизм;
  SBRF, MIX     - внутренние инструменты, ведущей биржи нет вообще - контроль.

Данные бесплатные, из ISS. Пишем в data/cache/{ASSET}_m1_front_ext.parquet
в том же формате, что и какао, чтобы работал тот же код симуляции.

    python scripts/fetch_other_m1.py [ASSET ...]
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import iss  # noqa: E402

CACHE = ROOT / "data" / "cache"
START = "2025-01-01"
MONTHS = "FGHJKMNQUVXZ"
ASSETS = {"SUGAR": "Su", "ORANGE": "OJ", "GOLD": "GD", "SBRF": "SR", "MIX": "MX"}


def contract_specs(asset: str) -> dict:
    """Шаг цены и стоимость шага по действующему контракту."""
    r = requests.get("https://iss.moex.com/iss/engines/futures/markets/forts/securities.json",
                     params={"iss.meta": "off",
                             "securities.columns": "SECID,ASSETCODE,MINSTEP,STEPPRICE,PREVPRICE"},
                     timeout=30).json()["securities"]
    df = pd.DataFrame(r["data"], columns=r["columns"])
    df = df[df["ASSETCODE"] == asset]
    if df.empty:
        raise RuntimeError(f"{asset}: нет действующих контрактов")
    row = df.iloc[0]
    return {"tick": float(row["MINSTEP"]), "step_price": float(row["STEPPRICE"]),
            "price": float(row["PREVPRICE"] or 0)}


def fetch(asset: str, prefix: str) -> None:
    start, end = date.fromisoformat(START), date.today()
    years = {str(y % 10) for y in range(start.year, end.year + 2)}
    frames = []
    for y in sorted(years):
        for m in MONTHS:
            secid = f"{prefix}{m}{y}"
            d = iss.candles(secid, str(start), str(end), iss.D1)
            if d.empty:
                continue
            b = iss.candles(secid, str(start), str(end), iss.M1)
            if b.empty:
                continue
            b["secid"] = secid
            frames.append(b)
            print(f"  {secid}: {len(b)} минуток {b['begin'].min().date()}..{b['begin'].max().date()}",
                  flush=True)
    if not frames:
        print(f"{asset}: данных нет")
        return
    b = pd.concat(frames, ignore_index=True)
    b["date"] = b["begin"].dt.normalize()
    daily = b.groupby(["date", "secid"], as_index=False)["volume"].sum()
    front = daily.loc[daily.groupby("date")["volume"].idxmax(), ["date", "secid"]]
    out = (b.merge(front, on=["date", "secid"]).sort_values("begin")
           .drop_duplicates("begin").reset_index(drop=True))
    out.to_parquet(CACHE / f"{asset}_m1_front_ext.parquet")
    spec = contract_specs(asset)
    print(f"{asset}: {len(out)} минуток, дней {out['begin'].dt.date.nunique()}, "
          f"шаг {spec['tick']}, стоимость шага {spec['step_price']} руб, "
          f"цена {spec['price']}, объём/мин {out['volume'].mean():.0f}")


if __name__ == "__main__":
    for a in sys.argv[1:] or list(ASSETS):
        print(f"== {a}", flush=True)
        fetch(a, ASSETS[a])
