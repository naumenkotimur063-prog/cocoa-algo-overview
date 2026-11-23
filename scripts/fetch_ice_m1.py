"""Минутки ICE Cocoa (CC@IFUS) из Финама в data/cache/ice_cc_m1_full.parquet.

Докачивает недостающие дни. У Финама лимит запросов (HTTP 429): идём по
дню за запрос с паузой, на 429 ждём и повторяем. Первый прогон 18.09.2026
без пауз упёрся в лимит и молча потерял всё после апреля 2025.

    python scripts/fetch_ice_m1.py [--after HH:MM]   --after - не начинать раньше
"""

from __future__ import annotations

import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.finam import FinamClient, FinamError  # noqa: E402
from src.marketdata import MSK  # noqa: E402

OUT = ROOT / "data" / "cache" / "ice_cc_m1_full.parquet"
START = date(2024, 9, 20)


def val(x) -> float:
    return float(x["value"]) if isinstance(x, dict) else float(x)


def main() -> None:
    if "--after" in sys.argv:
        hh, mm = map(int, sys.argv[sys.argv.index("--after") + 1].split(":"))
        start_at = datetime.now().replace(hour=hh, minute=mm, second=0)
        while datetime.now() < start_at:
            time.sleep(20)
    have = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame(columns=["begin"])
    done = set(pd.to_datetime(have["begin"]).dt.date) if len(have) else set()
    c = FinamClient()
    rows = []
    d = START
    last = date.today()
    while d < last:
        if d.weekday() >= 5 or d in done:
            d += timedelta(days=1)
            continue
        s = datetime.combine(d, datetime.min.time()).replace(tzinfo=timezone.utc)
        for attempt in range(8):
            try:
                r = c.bars("CC@IFUS", "TIME_FRAME_M1", s.strftime("%Y-%m-%dT%H:%M:%SZ"),
                           (s + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ"))
                break
            except FinamError as e:
                wait = 30 if "429" in str(e) else 5
                print(f"{d}: {str(e)[:60]} - жду {wait} с", flush=True)
                time.sleep(wait)
        else:
            sys.exit(f"{d}: не удалось за 8 попыток, останов - перезапуск докачает")
        for b in r.get("bars", []):
            rows.append((b["timestamp"], val(b["open"]), val(b["high"]), val(b["low"]),
                         val(b["close"]), val(b.get("volume", 0))))
        time.sleep(1.0)
        if d.day == 1:
            print(d, len(rows), flush=True)
        d += timedelta(days=1)
        if len(rows) and d.day == 1:
            save(have, rows)
    save(have, rows)


def save(have: pd.DataFrame, rows: list) -> None:
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["begin"] = pd.to_datetime(df["ts"]).dt.tz_convert(MSK).dt.tz_localize(None)
    df = pd.concat([have, df.drop(columns="ts")], ignore_index=True) if len(have) else df.drop(columns="ts")
    df["begin"] = pd.to_datetime(df["begin"])
    df = df.drop_duplicates("begin").sort_values("begin").reset_index(drop=True)
    df.to_parquet(OUT)
    print(f"сохранено: {df['begin'].min()} .. {df['begin'].max()}, дней {df['begin'].dt.date.nunique()}",
          flush=True)


if __name__ == "__main__":
    main()
