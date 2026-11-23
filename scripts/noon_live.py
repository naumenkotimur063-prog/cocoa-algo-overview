"""СТРАТЕГИЯ «ПОЛДЕНЬ». ТЕНЕВОЙ ТЕСТ.

Пробой диапазона первого часа ICE. Идея из работы Zarattini, Aziz (2023) про
opening range breakout, перенесённая на нашу точку отсчёта: для какао на
Мосбирже настоящее открытие - это не 07:00 (торги часто начинаются к 09:00),
а 11:45, когда открывается Нью-Йорк и приходит вся дневная информация.

ПРАВИЛО
  диапазон   максимум и минимум с 11:45 до 12:44 включительно
  вход       по рынку при выходе цены за границу диапазона, одна сделка в день
  стопа нет  (на бэктесте стоп ухудшал результат)
  выход      по рынку в 23:44

ПРОВЕРКА (какао, % на сделку после издержек)
  подбор (до 2026)   +0.236%, t 1.79, 352 сделки
  проверка (2026)    +0.124%, t 0.70, 233 сделки; кварталы +35.3 / -14.1 / +7.7%
Знак подтвердился, значимости нет - поэтому только тень. По кофе на подборе
стратегия убыточна, поэтому кофе здесь нет. С РАССВЕТОМ корреляция 0.20:
зарабатывает в основном в те дни, когда РАССВЕТ вне рынка.

ЗАЯВКИ НЕ ОТПРАВЛЯЮТСЯ. Контур только наблюдает и считает.

    python scripts/noon_live.py session     теневая сессия (12:45 - 23:45)
    python scripts/noon_live.py backfill     достроить архив по барам
    python scripts/noon_live.py report       сводка
    python scripts/noon_live.py status       что сейчас
"""

from __future__ import annotations

import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import iss, strategy  # noqa: E402
from src.finam import FinamClient, FinamError  # noqa: E402
from src.marketdata import finam_candles  # noqa: E402
from src.specs import SPECS  # noqa: E402
from src.storage import append_csv  # noqa: E402
from src.session_clock import leader_window  # noqa: E402

ASSET = "COCOA"
QTY = 1
RANGE_FROM, RANGE_TO = 11 * 60 + 45, 12 * 60 + 45   # [11:45, 12:45)
FLAT_MIN = 23 * 60 + 44
END_MIN = 23 * 60 + 45
POLL_SEC = 20
STALE_LIMIT_SEC = 15 * 60
STALE_GIVEUP_MIN = 30

DATA = ROOT / "data"
JOURNAL = DATA / "noon_journal.csv"
LOG = DATA / "noon.log"
START_MARK = DATA / "forward_test_start.txt"

COLUMNS = ["date", "mode", "asset", "symbol", "range_hi", "range_lo", "side",
           "entry_at", "entry_price", "bid", "ask", "spread_ticks", "exit_at",
           "exit_price", "gross_rub", "cost_rub", "pnl_rub", "pnl_pct", "status", "rules_version"]

RULES_VERSION = "2026-11-04-leader-clock"


def range_minutes(day: date) -> tuple[int, int]:
    start, _ = leader_window(ASSET, day)
    return start, start + 60


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except PermissionError:
        pass


def num(d: dict, field: str) -> float | None:
    v = d.get(field)
    return float(v["value"]) if isinstance(v, dict) and v.get("value") else None


def quote_age(q: dict) -> float:
    ts = q.get("timestamp")
    if not ts:
        return float("inf")
    return (datetime.now(timezone.utc)
            - datetime.fromisoformat(str(ts).replace("Z", "+00:00"))).total_seconds()


def mins_now() -> int:
    n = datetime.now()
    return n.hour * 60 + n.minute


def append_row(row: dict) -> None:
    row.setdefault("rules_version", RULES_VERSION)
    append_csv(JOURNAL, [row], COLUMNS, ["date"], ["date"])


def front_symbol() -> str:
    best, best_vol, today = None, -1.0, date.today()
    for secid in iss.live_contracts(ASSET)["SECID"].tolist():
        bars = iss.candles(secid, str(today - timedelta(days=3)), str(today), iss.D1)
        prior = bars[bars["begin"].dt.date < today] if not bars.empty else bars
        vol = float(prior["volume"].sum()) if not prior.empty else 0.0
        if vol > best_vol:
            best, best_vol = secid, vol
    if not best or best_vol <= 0:
        raise RuntimeError("не удалось определить фронтальный контракт")
    return f"{best}@RTSX"


def day_range(secid: str, d: date, client: FinamClient | None = None) -> tuple[float, float] | None:
    """Максимум и минимум первого часа ICE по минутным барам."""
    b = finam_candles(secid, str(d), str(d), 1, client=client)
    if b.empty:
        return None
    m = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    start, end = range_minutes(d)
    w = b[(m >= start) & (m < end)]
    if w.empty:
        return None
    return float(w["high"].max()), float(w["low"].min())


def money(side: int, entry: float, exit_px: float, prices_include_spread: bool = False) -> dict:
    spec = SPECS[ASSET]
    gross = side * (exit_px - entry) * spec.point_value * QTY
    cost = ((spec.side_cost(entry) + spec.side_cost(exit_px)) if prices_include_spread
            else spec.cost_rt(entry)) * QTY
    return {"gross_rub": round(gross, 2), "cost_rub": round(cost, 2),
            "pnl_rub": round(gross - cost, 2),
            "pnl_pct": round((gross - cost) / (entry * spec.point_value * QTY) * 100, 4)}


# --------------------------------------------------------------------------
# теневая сессия
# --------------------------------------------------------------------------

def cmd_session() -> None:
    today = date.today()
    if JOURNAL.exists() and str(today) in set(pd.read_csv(JOURNAL)["date"].astype(str)):
        log(f"за {today} запись уже есть, выхожу")
        return
    spec = SPECS[ASSET]
    client = FinamClient()
    symbol = front_symbol()
    range_start, range_end = range_minutes(today)
    while mins_now() < range_end:
        time.sleep(POLL_SEC)
    rng = day_range(symbol.split("@")[0], today, client)
    if rng is None:
        log("нет баров первого часа ICE - день пропущен")
        append_row({"date": str(today), "mode": "shadow", "asset": ASSET, "symbol": symbol,
                    "side": 0, "status": "нет данных за первый час ICE"})
        return
    hi, lo = rng
    log(f"[ПОЛДЕНЬ] теневой режим. Диапазон минут {range_start}..{range_end-1}: {lo} .. {hi} "
        f"(ширина {(hi / lo - 1) * 100:.2f}%). Вход по рынку на пробой, выход в 23:44.")
    log("заявки наружу не уходят")

    pos = None
    stale_since = None
    while mins_now() < END_MIN:
        try:
            q = client.last_quote(symbol)["quote"]
        except FinamError as e:
            log(f"котировка недоступна: {str(e)[:100]}")
            time.sleep(POLL_SEC)
            continue
        now = datetime.now()
        age = quote_age(q)
        if age > STALE_LIMIT_SEC:
            if stale_since is None:
                stale_since = now
                log(f"РЫНОК СТОИТ: котировке {age / 60:.0f} мин")
            if (now - stale_since).total_seconds() > STALE_GIVEUP_MIN * 60:
                log("рынок стоит слишком долго - закрываю сессию")
                break
            time.sleep(POLL_SEC)
            continue
        stale_since = None
        bid, ask, last = num(q, "bid"), num(q, "ask"), num(q, "last")
        if last is None:
            time.sleep(POLL_SEC)
            continue

        if pos is None:
            side = 1 if last > hi else (-1 if last < lo else 0)
            if side:
                px = (ask if side > 0 else bid) or last
                pos = {"side": side, "entry": px, "at": now,
                       "bid": bid, "ask": ask,
                       "spread": round(((ask - bid) / spec.tick) if bid and ask else float("nan"), 1)}
                log(f"ПРОБОЙ {'вверх' if side > 0 else 'вниз'}: цена {last}, "
                    f"вход {px} ({'покупка' if side > 0 else 'продажа'}), "
                    f"спред {pos['spread']} тик.")
        elif mins_now() >= FLAT_MIN:
            break
        time.sleep(POLL_SEC)

    now = datetime.now()
    row = {"date": str(today), "mode": "shadow", "asset": ASSET, "symbol": symbol,
           "range_hi": hi, "range_lo": lo, "side": 0, "status": "пробоя не было"}
    if pos:
        try:
            q = client.last_quote(symbol)["quote"]
            exit_px = (num(q, "bid") if pos["side"] > 0 else num(q, "ask")) or num(q, "last")
        except FinamError:
            exit_px = None
        row.update({"side": pos["side"], "entry_at": pos["at"].isoformat(timespec="seconds"),
                    "entry_price": pos["entry"], "bid": pos["bid"], "ask": pos["ask"],
                    "spread_ticks": pos["spread"],
                    "exit_at": now.isoformat(timespec="seconds"), "exit_price": exit_px,
                    "status": "закрыто" if exit_px else "выход не замерен"})
        if exit_px:
            row.update(money(pos["side"], pos["entry"], exit_px, prices_include_spread=True))
            log(f"выход {exit_px}, итог {row['pnl_pct']:+.3f}% ({row['pnl_rub']:+.0f} руб)")
    else:
        log("пробоя не было - сделки нет")
    append_row(row)
    log("сессия закончена")


# --------------------------------------------------------------------------
# восстановление архива
# --------------------------------------------------------------------------

def cmd_backfill() -> None:
    dry = "--dry-run" in sys.argv
    start = date.fromisoformat(START_MARK.read_text(encoding="utf-8").strip())
    spec = SPECS[ASSET]
    j = pd.read_csv(JOURNAL) if JOURNAL.exists() else pd.DataFrame(columns=COLUMNS)
    have = set(j["date"].astype(str)) if not j.empty else set()
    bars = strategy.front_contract_bars(ASSET, days=(date.today() - start).days + 5)
    bars["m"] = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    rows = []
    for d in sorted(x for x in bars["begin"].dt.date.unique() if start <= x <= date.today()):
        if str(d) in have:
            continue
        range_start, range_end = range_minutes(d)
        day = bars[bars["begin"].dt.date == d]
        w = day[(day["m"] >= range_start) & (day["m"] < range_end)]
        after = day[(day["m"] >= range_end) & (day["m"] <= FLAT_MIN)]
        if w.empty or after.empty:
            continue
        if after["m"].max() < FLAT_MIN - 60:          # день ещё не закончился
            continue
        hi, lo = float(w["high"].max()), float(w["low"].min())
        up = after[after["high"] >= hi + spec.tick]
        dn = after[after["low"] <= lo - spec.tick]
        row = {c: None for c in COLUMNS}
        row.update({"date": str(d), "mode": "reconstructed", "asset": ASSET,
                    "symbol": f"{day['secid'].iloc[-1]}@RTSX", "range_hi": hi,
                    "range_lo": lo, "side": 0, "status": "пробоя не было, восстановлено по барам"})
        if not up.empty or not dn.empty:
            first_up = up["begin"].iloc[0] if not up.empty else None
            first_dn = dn["begin"].iloc[0] if not dn.empty else None
            if first_up is not None and first_dn is not None and first_up == first_dn:
                row["status"] = "неопределённый порядок пробоев в одном баре; результат не оценён"
                rows.append(row)
                continue
            side = 1 if (first_dn is None or (first_up is not None and first_up < first_dn)) else -1
            at = first_up if side > 0 else first_dn
            entry = (hi + spec.tick) if side > 0 else (lo - spec.tick)
            bar_open = float(after.loc[after["begin"] == at, "open"].iloc[0])
            entry = max(entry, bar_open) if side > 0 else min(entry, bar_open)
            exit_px = float(after["close"].iloc[-1])
            row.update({"side": side, "entry_at": at.isoformat(timespec="seconds"),
                        "entry_price": entry, "exit_at": after["begin"].iloc[-1].isoformat(timespec="seconds"),
                        "exit_price": exit_px, "status": "закрыто, восстановлено по барам",
                        **money(side, entry, exit_px)})
        rows.append(row)
    print(f"восстановлено дней {len(rows)}, из них со сделкой "
          f"{len([r for r in rows if r['side']])}")
    if rows and not dry:
        for row in rows:
            row["rules_version"] = RULES_VERSION
        append_csv(JOURNAL, rows, COLUMNS, ["date"], ["date"])
        print("записано")


def cmd_report() -> None:
    if not JOURNAL.exists():
        sys.exit("журнала ещё нет")
    j = pd.read_csv(JOURNAL)
    if "--include-legacy" not in sys.argv:
        if "rules_version" not in j:
            print("Все записи относятся к фиксированным часам старой версии; архив: --include-legacy")
            return
        j = j[j["rules_version"] == RULES_VERSION]
    t = j[(j["side"] != 0) & j["pnl_pct"].notna()]
    print(f"ПОЛДЕНЬ. Дней {len(j)} ({j['date'].min()}..{j['date'].max()}), "
          f"сделок {len(t)}, живых {int((t['mode'] != 'reconstructed').sum()) if len(t) else 0}")
    if t.empty:
        return
    print(f"итог {t['pnl_pct'].sum():+.2f}%, на сделку {t['pnl_pct'].mean():+.3f}%, "
          f"прибыльных {(t['pnl_pct'] > 0).mean() * 100:.0f}%, "
          f"покупок {int((t['side'] > 0).sum())}, продаж {int((t['side'] < 0).sum())}")
    print(t[["date", "mode", "range_lo", "range_hi", "side", "entry_price",
             "exit_price", "pnl_pct"]].to_string(index=False))


def cmd_status() -> None:
    start, end = range_minutes(date.today())
    print(f"сейчас {datetime.now():%H:%M:%S}; диапазон минут {start}..{end-1}, "
          f"вход после {end // 60:02d}:{end % 60:02d}, выход 23:44")
    if JOURNAL.exists():
        j = pd.read_csv(JOURNAL)
        print(j.tail(5)[["date", "mode", "range_lo", "range_hi", "side",
                         "entry_price", "exit_price", "pnl_pct", "status"]].to_string(index=False))


# --------------------------------------------------------------------------
# живой режим: настоящие заявки
# --------------------------------------------------------------------------

def cmd_live() -> None:
    """Breakout with confirmed market executions and STOP independent of quotes."""
    if "--live" not in sys.argv:
        sys.exit("Нужен --live")
    from src.live_exec import Broker
    from src.live_session import run_market_session
    acct=sys.argv[sys.argv.index("--account")+1] if "--account" in sys.argv else None
    symbol=front_symbol()
    br=Broker("noon_cocoa",log,qty=QTY,account_id=acct)
    range_cache={}
    start,end=range_minutes(date.today())
    def signal():
        if "bounds" not in range_cache:
            bounds=day_range(symbol.split("@")[0],date.today(),br.client)
            if bounds is None:
                raise RuntimeError("Нет полного первого часа; вход запрещён")
            range_cache["bounds"]=bounds
        q=br.client.last_quote(symbol)["quote"]
        if quote_age(q)>STALE_LIMIT_SEC:
            return 0
        last=num(q,"last")
        hi,lo=range_cache["bounds"]
        return 1 if last and last>hi else (-1 if last and last<lo else 0)
    result=run_market_session(br,symbol,SPECS[ASSET],signal,end,FLAT_MIN)
    if result:
        from src.storage import append_csv
        row={"date":str(date.today()),"mode":"live","asset":ASSET,"symbol":symbol,
             "range_hi":range_cache["bounds"][0],"range_lo":range_cache["bounds"][1],
             "status":"ЖИВАЯ СДЕЛКА",**result}
        append_csv(DATA/"live_noon_journal.csv",[row],COLUMNS,["date"],["date"])


COMMANDS = {"session": cmd_session, "live": cmd_live,
            "backfill": cmd_backfill, "report": cmd_report,
            "status": cmd_status}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd not in COMMANDS:
        sys.exit(f"команды: {', '.join(COMMANDS)}")
    COMMANDS[cmd]()
