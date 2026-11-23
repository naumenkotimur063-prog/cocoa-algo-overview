"""Внутридневной курс доллара (фьючерс Si) - для устранения заглядывания в будущее.

В первой версии справедливая цена на 11:00 считалась по ДНЕВНОМУ закрытию Si.
Закрытие известно только вечером, значит в 11:00 такой информации нет.
Поскольку цена какао на Мосбирже = ICE * USDRUB, внутридневное движение курса
двигает какао напрямую, и утечка искажает результат.

Качаем 10-минутки: для курса этой точности достаточно, а объём данных
в десять раз меньше минуток.

Результат: data/raw/si_m10.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import iss  # noqa: E402

RAW = ROOT / "data" / "raw"
MONTHS, YEARS = "HMUZ", "4567"      # Si исполняется в марте, июне, сентябре, декабре


if __name__ == "__main__":
    frames = []
    for y in YEARS:
        for m in MONTHS:
            secid = f"Si{m}{y}"
            df = iss.candles(secid, "2024-09-01", "2027-12-31", iss.M10)
            if df.empty:
                continue
            frames.append(df)
            print(f"  {secid}: {len(df):>6} десятиминуток  "
                  f"{df['begin'].min():%Y-%m-%d} .. {df['begin'].max():%Y-%m-%d}")

    all_si = pd.concat(frames, ignore_index=True)
    all_si["date"] = all_si["begin"].dt.normalize()

    # на каждый день оставляем самый ликвидный контракт (ближний)
    daily = all_si.groupby(["date", "secid"], as_index=False)["volume"].sum()
    front = daily.loc[daily.groupby("date")["volume"].idxmax(), ["date", "secid"]]
    si = all_si.merge(front, on=["date", "secid"])

    # Si котируется в пунктах: 1 пункт = 0.001 рубля за доллар
    si["usdrub"] = si["close"] / 1000.0
    si = si[["date", "begin", "secid", "usdrub", "volume"]].sort_values("begin")

    si.to_parquet(RAW / "si_m10.parquet", index=False)
    print(f"\nвсего {len(si):,} баров за {si['date'].nunique()} дней")
    print(f"курс на конец периода: {si['usdrub'].iloc[-1]:.2f}")
    print(f"сохранено -> {RAW / 'si_m10.parquet'}")
