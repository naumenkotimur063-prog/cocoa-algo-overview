"""Шаг 4а: разведка бесплатных источников для справедливой цены.

Справедливая цена = ICE Cocoa (USD/т) / 1000 * USDRUB.
Значит нужны две серии: какао на ICE и курс доллара.

Проверяем, что вообще доступно бесплатно и с какой глубиной истории.
Ничего не скачиваем "на всякий случай" - сначала смотрим, что отдают.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import iss  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def try_yahoo(symbol: str, rng: str = "2y", interval: str = "1d") -> None:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    try:
        r = requests.get(url, params={"range": rng, "interval": interval},
                         headers=UA, timeout=30)
        if r.status_code != 200:
            print(f"  Yahoo {symbol:10} [{interval}] -> HTTP {r.status_code}")
            return
        res = r.json()["chart"]["result"]
        if not res:
            print(f"  Yahoo {symbol:10} [{interval}] -> пусто")
            return
        ts = res[0]["timestamp"]
        close = res[0]["indicators"]["quote"][0]["close"]
        s = pd.Series(close, index=pd.to_datetime(ts, unit="s")).dropna()
        print(f"  Yahoo {symbol:10} [{interval}] -> {len(s):>5} точек, "
              f"{s.index.min():%Y-%m-%d}..{s.index.max():%Y-%m-%d}, "
              f"последняя {s.iloc[-1]:.2f}")
    except Exception as e:
        print(f"  Yahoo {symbol:10} [{interval}] -> ОШИБКА {type(e).__name__}: {e}")


def try_stooq(symbol: str) -> None:
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    try:
        r = requests.get(url, headers=UA, timeout=30)
        txt = r.text.strip()
        if not txt.lower().startswith("date"):
            print(f"  Stooq {symbol:10} -> нет данных ({txt[:40]!r})")
            return
        df = pd.read_csv(io.StringIO(txt), parse_dates=["Date"])
        print(f"  Stooq {symbol:10} -> {len(df):>5} точек, "
              f"{df['Date'].min():%Y-%m-%d}..{df['Date'].max():%Y-%m-%d}, "
              f"последняя {df['Close'].iloc[-1]:.2f}")
    except Exception as e:
        print(f"  Stooq {symbol:10} -> ОШИБКА {type(e).__name__}: {e}")


def try_moex_usdrub() -> None:
    """Курс доллара с самой Мосбиржи: фьючерсы Si (USD/RUB) через тот же ISS."""
    live = iss.live_contracts("Si")
    print(f"  живые контракты Si: {', '.join(live['SECID'].tolist()) or '(нет)'}")
    for secid in live["SECID"].head(2):
        d1 = iss.candles(secid, "2024-09-01", "2027-12-31", iss.D1)
        if d1.empty:
            print(f"  ISS   {secid:10} -> пусто")
            continue
        print(f"  ISS   {secid:10} -> {len(d1):>5} дней, "
              f"{d1['begin'].min():%Y-%m-%d}..{d1['begin'].max():%Y-%m-%d}, "
              f"последняя {d1['close'].iloc[-1]:.0f}")


def try_cbr() -> None:
    """Официальный курс ЦБ - опорный курс, к которому привязано много чего."""
    url = "https://www.cbr.ru/scripts/XML_dynamic.asp"
    try:
        r = requests.get(url, params={"date_req1": "01/09/2024",
                                      "date_req2": "08/09/2026",
                                      "VAL_NM_RQ": "R01235"},
                         headers=UA, timeout=30)
        df = pd.read_xml(io.StringIO(r.text))
        print(f"  ЦБ РФ USD/RUB      -> {len(df):>5} дней, последняя запись в ответе")
    except Exception as e:
        print(f"  ЦБ РФ USD/RUB      -> ОШИБКА {type(e).__name__}: {e}")


if __name__ == "__main__":
    print("=" * 72)
    print("ЦЕНА КАКАО НА ICE")
    print("=" * 72)
    for sym in ("CC=F", "CJ=F"):          # CC=F - ICE US Cocoa, CJ=F - London
        try_yahoo(sym, "2y", "1d")
    try_yahoo("CC=F", "60d", "1h")        # внутридневные, если отдают
    for sym in ("cc.f", "ccf"):
        try_stooq(sym)

    print("\n" + "=" * 72)
    print("КУРС ДОЛЛАРА")
    print("=" * 72)
    try_moex_usdrub()
    try_cbr()
    try_yahoo("RUB=X", "2y", "1d")
