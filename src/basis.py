"""Базис какао Мосбиржа - ICE для РАССВЕТА ДО СХОЖДЕНИЯ.

    справедливая цена = ICE (USD/т) / 1000 x курс (фьючерс Si / 1000)
    базис, %          = (ln Мосбиржа - ln справедливой) x 100
    норма             = базис на закрытии ICE в предыдущий торговый день
    схождение         = side * (базис - норма) >= 0

Всё берётся у Финама: у ISS минутки отстают на 15 минут, а ICE там нет.
Курс - фьючерс Si с наибольшим объёмом; норма и текущий базис считаются по
одному и тому же контракту Si, иначе в день смены контракта базис скакнёт
на разницу сроков.

Исследование: scripts/research_dawn_converge.py.
"""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta, timezone

import pandas as pd

from . import strategy
from .finam import FinamClient, FinamError
from .marketdata import MSK, finam_candles

ICE_SYMBOL = "CC@IFUS"
MONTHS = "HMUZ"


def _val(node) -> float:
    return float(node["value"]) if isinstance(node, dict) else float(node)


def si_symbol(client: FinamClient) -> str:
    """Фьючерс Si с наибольшим объёмом среди ближайших квартальных."""
    y = date.today().year % 10
    best, best_vol = None, -1.0
    for yy in (y, (y + 1) % 10):
        for m in MONTHS:
            sym = f"Si{m}{yy}@RTSX"
            try:
                q = client.last_quote(sym)["quote"]
            except FinamError:
                continue
            ts = datetime.fromisoformat(q["timestamp"].replace("Z", "+00:00"))
            if datetime.now(timezone.utc) - ts > timedelta(days=2):
                continue
            vol = _val(q.get("volume", {"value": 0}))
            if vol > best_vol:
                best, best_vol = sym, vol
    if best is None:
        raise RuntimeError("не найден торгуемый фьючерс Si")
    return best


def basis(moex: float, ice: float, usd_fut: float) -> float:
    return (math.log(moex) - math.log(ice / 1000 * usd_fut / 1000)) * 100


def ice_bars(client: FinamClient, d0: date, d1: date) -> pd.DataFrame:
    """Пятиминутки ICE по МСК. known_at - когда бар полностью известен."""
    s = datetime.combine(d0, time()).replace(tzinfo=timezone.utc)
    e = datetime.combine(d1 + timedelta(days=1), time()).replace(tzinfo=timezone.utc)
    rows, cur = [], s
    while cur < e:
        ce = min(cur + timedelta(days=5), e)
        r = client.bars(ICE_SYMBOL, "TIME_FRAME_M5", cur.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        ce.strftime("%Y-%m-%dT%H:%M:%SZ"))
        rows.extend(r.get("bars", []))
        cur = ce
    if not rows:
        return pd.DataFrame(columns=["begin", "close", "known_at"])
    df = pd.DataFrame({
        "begin": [datetime.fromisoformat(b["timestamp"].replace("Z", "+00:00"))
                  .astimezone(MSK).replace(tzinfo=None) for b in rows],
        "close": [_val(b["close"]) for b in rows],
    }).drop_duplicates("begin").sort_values("begin").reset_index(drop=True)
    df["known_at"] = df["begin"] + timedelta(minutes=5)
    return df


def day_basis(client: FinamClient, d: date, moex_secid: str, si_sym: str,
              ice: pd.DataFrame | None = None) -> pd.DataFrame:
    """Поминутный базис за день d в часы ICE: begin, t, moex, ice, si, basis."""
    ice = ice if ice is not None else ice_bars(client, d, d)
    moex = finam_candles(moex_secid, str(d), str(d), 1, client=client)
    si = finam_candles(si_sym.split("@")[0], str(d), str(d), 1, client=client)
    if moex.empty or si.empty or ice.empty:
        return pd.DataFrame()
    m = moex[["begin", "close"]].rename(columns={"close": "moex"})
    m["t"] = m["begin"] + timedelta(minutes=1)
    m = pd.merge_asof(m.sort_values("t"), ice[["known_at", "close"]].rename(columns={"close": "ice"}),
                      left_on="t", right_on="known_at", direction="backward")
    si2 = si[["begin", "close"]].rename(columns={"close": "si"})
    si2["si_at"] = si2["begin"] + timedelta(minutes=1)
    m = pd.merge_asof(m.sort_values("t"), si2[["si_at", "si"]], left_on="t", right_on="si_at",
                      direction="backward")
    m = m[(m["t"] - m["known_at"]) <= timedelta(minutes=10)].dropna(subset=["ice", "si"])
    m = m[m["begin"].dt.date == d]
    m["basis"] = [basis(a, b, c) for a, b, c in zip(m["moex"], m["ice"], m["si"])]
    return m.reset_index(drop=True)


def prev_trading_day(client: FinamClient, d: date, moex_secid: str) -> date | None:
    for k in range(1, 8):
        p = d - timedelta(days=k)
        if p.weekday() >= 5:
            continue
        if not finam_candles(moex_secid, str(p), str(p), 1, client=client).empty:
            return p
    return None


def norm(client: FinamClient, d: date, moex_secid: str, si_sym: str) -> tuple[float, str] | None:
    """Норма базиса для дня d: базис на закрытии ICE в последний день, когда
    торговали ОБЕ биржи.

    Предыдущий день Мосбиржи не годится сам по себе: 07.09.2026 в США был
    День труда, ICE не торговала, норма выходила пустой, и 08.09 выход
    молча ушёл на закрытие ICE вместо схождения. Поэтому идём назад, пока
    не найдём день с базисом, но не дальше недели.
    """
    cur = d
    for _ in range(5):
        p = prev_trading_day(client, cur, moex_secid)
        if p is None or (d - p).days > 7:
            return None
        b = day_basis(client, p, moex_secid, si_sym)
        if not b.empty:
            cm = strategy.ice_close_minute(p)
            b = b[b["begin"].dt.hour * 60 + b["begin"].dt.minute < cm]
            if not b.empty:
                return float(b["basis"].iloc[-1]), f"{p} {b['begin'].iloc[-1]:%H:%M}"
        cur = p
    return None


def basis_now(client: FinamClient, moex_sym: str, si_sym: str) -> tuple[float, float] | None:
    """(базис, цена Мосбиржи) по живым котировкам. None - ICE не торгуется."""
    now = datetime.now(timezone.utc)
    qs = {}
    for sym in (moex_sym, ICE_SYMBOL, si_sym):
        q = client.last_quote(sym)["quote"]
        ts = datetime.fromisoformat(q["timestamp"].replace("Z", "+00:00"))
        last = q.get("last")
        if last is None:
            return None
        qs[sym] = (_val(last), (now - ts).total_seconds())
    if qs[ICE_SYMBOL][1] > 10 * 60:
        return None
    return basis(qs[moex_sym][0], qs[ICE_SYMBOL][0], qs[si_sym][0]), qs[moex_sym][0]
