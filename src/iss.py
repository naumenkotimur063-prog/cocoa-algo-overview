"""Клиент MOEX ISS для срочного рынка (FORTS).

ISS открыт, авторизация не нужна. Отдаёт максимум 500 строк за запрос,
поэтому всё тянем постранично.

Метки времени свечей - в МСК (проверено: торговый день идёт 07:00-23:50,
что совпадает с расписанием FORTS с утренней сессией).
"""

from __future__ import annotations

import time
from typing import Iterator

import pandas as pd
import requests

BASE = "https://iss.moex.com/iss"
FORTS = f"{BASE}/engines/futures/markets/forts"

# Интервалы свечей в терминах ISS
M1, M10, H1, D1 = 1, 10, 60, 24

_session = requests.Session()
_session.headers["User-Agent"] = "cocoa-research/0.1"


def _get(url: str, params: dict) -> dict:
    for attempt in range(5):
        try:
            r = _session.get(url, params=params, timeout=60)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def _paged(url: str, block: str, params: dict) -> Iterator[list]:
    """ISS режет ответ по 500 строк - идём по страницам, пока не кончится."""
    start = 0
    while True:
        payload = _get(url, {**params, "iss.meta": "off", "start": start})
        rows = payload[block]["data"]
        if not rows:
            return
        yield from rows
        if len(rows) < 500:
            return
        start += len(rows)


def live_contracts(asset_code: str = "COCOA") -> pd.DataFrame:
    """Контракты, которые торгуются прямо сейчас."""
    payload = _get(
        f"{FORTS}/securities.json",
        {
            "iss.meta": "off",
            "securities.columns": "SECID,SHORTNAME,LASTTRADEDATE,PREVSETTLEPRICE,ASSETCODE",
        },
    )
    sec = payload["securities"]
    df = pd.DataFrame(sec["data"], columns=sec["columns"])
    return df[df["ASSETCODE"] == asset_code].reset_index(drop=True)


def candles(secid: str, start: str, end: str, interval: int = M1) -> pd.DataFrame:
    """Свечи по инструменту. Работает и для истёкших контрактов.

    Возвращает пустой DataFrame, если данных нет - так удобнее перебирать
    контракты-кандидаты, не зная заранее, какие существовали.
    """
    rows = list(
        _paged(
            f"{FORTS}/securities/{secid}/candles.json",
            "candles",
            {"interval": interval, "from": start, "till": end},
        )
    )
    cols = ["open", "close", "high", "low", "value", "volume", "begin", "end"]
    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows, columns=cols)
    df["begin"] = pd.to_datetime(df["begin"])
    df["end"] = pd.to_datetime(df["end"])
    for c in ("open", "close", "high", "low", "value", "volume"):
        df[c] = pd.to_numeric(df[c])
    df.insert(0, "secid", secid)
    return df.sort_values("begin").reset_index(drop=True)
