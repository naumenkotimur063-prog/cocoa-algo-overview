"""Свечи с автоматическим переключением источника: ISS, при отказе - Финам.

10.09.2026 Мосбиржа лежала несколько часов, и сбор данных встал целиком, хотя
рынок торговался и данные существовали у брокера. Один источник - точка отказа
всей системы, поэтому добавлен резерв.

Наружу отдаётся ровно тот же формат, что и у iss.candles: колонки
secid/open/close/high/low/value/volume/begin/end, время в МСК. Вызывающий код
не должен знать, откуда пришли данные.

Различия, которые здесь скрываются:
  - у Финама метки времени в UTC, у ISS в МСК (сдвиг +3 часа);
  - у Финама тикер вида CCX6@RTSX, у ISS просто CCX6;
  - Финам отдаёт около 2000 баров за запрос, поэтому длинные периоды
    приходится тянуть кусками;
  - поле value (оборот) Финам не даёт, как и ISS, - оставляем нулями.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd

from . import iss

MSK = timezone(timedelta(hours=3))
_TF = {1: "TIME_FRAME_M1", 10: "TIME_FRAME_M5", 60: "TIME_FRAME_H1", 24: "TIME_FRAME_D"}
COLS = ["secid", "open", "close", "high", "low", "value", "volume", "begin", "end"]


class BothSourcesFailed(RuntimeError):
    pass


def _val(node) -> float:
    return float(node["value"]) if isinstance(node, dict) else float(node)


def finam_candles(secid: str, start: str, end: str, interval: int = 1,
                  client=None) -> pd.DataFrame:
    """Свечи у Финама, приведённые к формату ISS."""
    from .finam import FinamClient

    client = client or FinamClient()
    tf = _TF.get(interval, "TIME_FRAME_M1")
    d0 = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    d1 = datetime.fromisoformat(end).replace(tzinfo=timezone.utc) + timedelta(days=1)

    rows, cursor = [], d0
    step = timedelta(days=1 if interval == 1 else 3 if interval == 10 else 30)
    while cursor < d1:
        chunk_end = min(cursor + step, d1)
        r = client.bars(f"{secid}@RTSX", tf,
                        cursor.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        chunk_end.strftime("%Y-%m-%dT%H:%M:%SZ"))
        rows.extend(r.get("bars", []))
        cursor = chunk_end

    if not rows:
        return pd.DataFrame(columns=COLS)

    df = pd.DataFrame({
        "secid": secid,
        "open": [_val(b["open"]) for b in rows],
        "close": [_val(b["close"]) for b in rows],
        "high": [_val(b["high"]) for b in rows],
        "low": [_val(b["low"]) for b in rows],
        "value": 0.0,
        "volume": [_val(b["volume"]) for b in rows],
        "begin": [datetime.fromisoformat(b["timestamp"].replace("Z", "+00:00"))
                  .astimezone(MSK).replace(tzinfo=None) for b in rows],
    })
    df["end"] = df["begin"] + timedelta(minutes=interval if interval < 24 else 0)
    if interval == 10:
        # The API supplies M5; expose real M10 bars rather than mislabelling M5.
        df = (df.set_index("begin").resample("10min").agg(
            {"secid":"last", "open":"first", "close":"last", "high":"max",
             "low":"min", "value":"sum", "volume":"sum"}).dropna(subset=["close"]).reset_index())
        df["end"] = df["begin"] + timedelta(minutes=10)
    return (df.drop_duplicates(subset=["begin"])
            .sort_values("begin").reset_index(drop=True)[COLS])


def candles(secid: str, start: str, end: str, interval: int = 1,
            prefer: str = "iss") -> pd.DataFrame:
    """Свечи из доступного источника. Пустой ответ ISS ошибкой не считаем:
    у истёкших контрактов его возвращает и исправный сервер."""
    errors = {}
    order = ("iss", "finam") if prefer == "iss" else ("finam", "iss")

    for source in order:
        try:
            if source == "iss":
                return iss.candles(secid, start, end, interval)
            return finam_candles(secid, start, end, interval)
        except Exception as e:                       # noqa: BLE001
            errors[source] = f"{type(e).__name__}: {str(e)[:80]}"

    raise BothSourcesFailed(
        "Оба источника недоступны — " +
        "; ".join(f"{k}: {v}" for k, v in errors.items())
    )


def available() -> dict[str, bool]:
    """Быстрая проверка живости источников - для диагностики."""
    out = {}
    try:
        out["iss"] = not iss.live_contracts("COCOA").empty
    except Exception:                                # noqa: BLE001
        out["iss"] = False
    try:
        from .finam import FinamClient
        out["finam"] = bool(FinamClient()._jwt())
    except Exception:                                # noqa: BLE001
        out["finam"] = False
    return out
