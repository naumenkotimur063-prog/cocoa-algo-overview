"""СТРАТЕГИЯ «ЗАСАДА НА ЗАКАТЕ». ТЕНЕВОЙ ТЕСТ.

Единственный вариант ЗАСАДЫ, прошедший отложенную проверку (18-19.09.2026,
scripts/research_ambush_improve.py). Идея: после закрытия ICE новой информации
о справедливой цене какао и кофе почти нет, поэтому резкий уход Мосбиржи на
процент - шум, который откатывается. На том же зарабатывает РАССВЕТ утром.

ПРАВИЛО
  окно      от закрытия ICE (20:30 летом, 21:30 зимой) до 23:30
  слот      каждые 5 минут ставим ДВЕ заявки: покупка на 1.0% ниже последней
            цены и продажа на 1.0% выше
  налив     исполнившаяся заявка остаётся, вторая снимается; ждём 60 минут
  выход     пассивная лимитка на цене постановки (ref); если не взяли -
            по рынку в 23:44
  стопа нет: на бэктесте стопы только ухудшали результат

ПРОВЕРКА (% на сделку после издержек, все циклы)
  какао   подбор +0.255% (t 3.8)   проверка +0.146% (t 1.5)
  кофе    подбор +0.290% (t 3.1)   проверка +0.604% (t 2.9)
Один контракт: какао 67 сделок за 2 года (+0.315% на сделку), кофе 33 (+0.391%).
Сделки редкие - 2.4 и 1.6 в месяц.

session/backfill/report — теневые команды, без заявок. Отдельная команда
live отправляет заявки через Broker только при явных разрешениях.

    python scripts/dusk_live.py session     теневая сессия (до 23:45)
    python scripts/dusk_live.py backfill    достроить архив по минутным барам
    python scripts/dusk_live.py report      сводка по журналу
    python scripts/dusk_live.py status      что происходит сейчас
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import iss, strategy  # noqa: E402
from src.finam import FinamClient, FinamError  # noqa: E402
from src.specs import SPECS  # noqa: E402
from src.storage import append_csv, atomic_json  # noqa: E402
from src.session_clock import leader_window, leader_closed, CalendarUnavailable  # noqa: E402

# Часы ведущей биржи в нью-йоркском времени. ICE: какао и кофе 04:45-13:30,
# апельсиновый сок 08:00-14:00. Пересчёт в московские минуты - по дате, чтобы
# летнее и зимнее время учитывалось само.
LEADER_NY = {"COCOA": (4 * 60 + 45, 13 * 60 + 30),
             "COFFEE": (4 * 60 + 45, 13 * 60 + 30),
             "ORANGE": (8 * 60, 14 * 60)}
# Сок добавлен 20.09.2026 только в утреннее окно: у него тишина длится до
# 15:00 (+0.237% и +0.297% на сделку в 2025 и 2026), а вечернее окно после
# 21:00 даёт ноль.
QTY = 1
OFFSET_PCT = 1.0          # отступ заявки от последней цены
WAIT_MIN = 60             # сколько ждём налива
SLOT_MIN = 5              # как часто ставим новую пару заявок

# Два окна, когда ICE закрыта, - один и тот же механизм, разные журналы.
# Утреннее добавлено 20.09.2026: на проверке 2026 года какао +0.096%,
# кофе +0.052% на сделку (подбор: +0.229% и +0.045%). Слабее вечернего,
# но знак тот же на обоих инструментах.
MORNING = "--morning" in sys.argv
ASSETS = ["COCOA", "COFFEE", "ORANGE"] if MORNING else ["COCOA", "COFFEE"]
VARIANT = "ЗАСАДА В ТИШИНЕ, утро" if MORNING else "ЗАСАДА НА ЗАКАТЕ"
SFX = "_morning" if MORNING else ""
MORNING_START = 9 * 60
POLL_SEC = 20
DEPTH_TICKS = 2           # для восстановления по барам: проход уровня

STALE_LIMIT_SEC = 15 * 60
STALE_GIVEUP_MIN = 20
GAP_LIMIT_SEC = POLL_SEC * 6

DATA = ROOT / "data"
JOURNAL = DATA / f"dusk{SFX}_journal.csv"
STATE = DATA / f"dusk{SFX}_state.json"
LOG = DATA / f"dusk{SFX}.log"
START_MARK = DATA / "forward_test_start.txt"

FLAT_NOW: dict[str, int] = {}    # минута выхода по каждому инструменту

COLUMNS = ["cycle_id", "mode", "day", "asset", "symbol", "slot_at", "ref_price",
           "level_up", "level_dn", "side", "fill_at", "fill_price", "target",
           "exit_at", "exit_price", "how", "gross_rub", "cost_rub", "pnl_rub",
           "pnl_pct", "note", "rules_version"]

RULES_VERSION = "2026-11-04-bounded-exit"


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
    t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - t).total_seconds()


def mins_now() -> int:
    n = datetime.now()
    return n.hour * 60 + n.minute


def round_away(price: float, side: int, tick: float) -> float:
    """Округляем уровень ОТ рынка: продажу вверх, покупку вниз."""
    steps = price / tick
    n = -(-steps // 1) if side < 0 else steps // 1
    return round(n * tick, 6)


def read_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def write_state(s: dict) -> None:
    atomic_json(STATE, s)


def append_journal(rows: list[dict]) -> None:
    for row in rows:
        row.setdefault("rules_version", RULES_VERSION)
    append_csv(JOURNAL, rows, COLUMNS, ["asset", "slot_at"], ["slot_at", "asset"])


def front_symbol(asset: str) -> str:
    """Фронтальный контракт на сегодня; при сбое ISS берём вчерашний из состояния."""
    try:
        best, best_vol, today = None, -1.0, date.today()
        for secid in iss.live_contracts(asset)["SECID"].tolist():
            bars = iss.candles(secid, str(today - timedelta(days=3)), str(today), iss.D1)
            prior = bars[bars["begin"].dt.date < today] if not bars.empty else bars
            vol = float(prior["volume"].sum()) if not prior.empty else 0.0
            if vol > best_vol:
                best, best_vol = secid, vol
        if best and best_vol > 0:
            return f"{best}@RTSX"
    except Exception as e:                       # noqa: BLE001
        log(f"{asset}: ISS недоступен ({type(e).__name__}), символ из состояния")
    prev = read_state().get("symbols", {}).get(asset)
    if not prev:
        raise RuntimeError(f"{asset}: не удалось определить фронтальный контракт")
    return prev


ICE_SYMBOL = "CC@IFUS"
ICE_STALE_SEC = 30 * 60


def ice_is_trading(client: FinamClient) -> bool | None:
    """Торгует ли сейчас ведущая биржа. None - непонятно (нет связи)."""
    try:
        return quote_age(client.last_quote(ICE_SYMBOL)["quote"]) < ICE_STALE_SEC
    except FinamError as e:
        log(f"ICE: котировка недоступна ({str(e)[:60]}) - считаю, что торгует")
        return None


def leader_msk(asset: str, d: date) -> tuple[int, int]:
    """Открытие и закрытие ведущей биржи в московских минутах на дату d."""
    from datetime import time as _time
    from zoneinfo import ZoneInfo
    o, c = LEADER_NY[asset]
    out = []
    for ny in (o, c):
        t = datetime.combine(d, _time(ny // 60, ny % 60),
                             tzinfo=ZoneInfo("America/New_York")).astimezone(ZoneInfo("Europe/Moscow"))
        out.append(t.hour * 60 + t.minute)
    return out[0], out[1]


def windows(asset: str, d: date) -> tuple[int, int, int]:
    """Начало окна, последний слот и минута принудительного выхода."""
    op, cl = leader_window(asset, d)
    if MORNING:
        if leader_closed(d):
            return MORNING_START, 23 * 60 + 30, 23 * 60 + 44
        return MORNING_START, op - WAIT_MIN, op - 1
    return cl, 23 * 60 + 30, 23 * 60 + 44


def money(asset: str, side: int, entry: float, exit_px: float, maker_out: bool) -> dict:
    spec = SPECS[asset]
    gross = side * (exit_px - entry) * spec.point_value * QTY
    cost = spec.cost_rt(entry, maker_in=True, maker_out=maker_out) * QTY
    return {"gross_rub": round(gross, 2), "cost_rub": round(cost, 2),
            "pnl_rub": round(gross - cost, 2),
            "pnl_pct": round((gross - cost) / (entry * spec.point_value * QTY) * 100, 4)}


# --------------------------------------------------------------------------
# теневая сессия
# --------------------------------------------------------------------------

def cmd_session() -> None:
    today = date.today()
    client = FinamClient()                      # только чтение, заявок нет
    symbols, specs, win = {}, {}, {}
    for a in ASSETS:
        symbols[a] = front_symbol(a)
        specs[a] = SPECS[a]
        win[a] = list(windows(a, today))        # [начало, последний слот, выход]
        FLAT_NOW[a] = win[a][2]
    start = min(w[0] for w in win.values())
    st = read_state()
    st["symbols"] = symbols
    write_state(st)

    log(f"[{VARIANT}] теневой режим. Отступ {OFFSET_PCT}%, ожидание {WAIT_MIN} мин, "
        f"выход на цене постановки или по рынку в конце окна.")
    for a in ASSETS:
        b, l, f = win[a]
        log(f"  {a} ({symbols[a]}): слоты {b // 60}:{b % 60:02d}-{l // 60}:{l % 60:02d}, "
            f"выход {f // 60}:{f % 60:02d}")
    log("заявки наружу не уходят: это только наблюдение")

    cycles: dict[str, list[dict]] = {a: [] for a in ASSETS}
    last_slot: dict[str, datetime | None] = {a: None for a in ASSETS}
    pending: list[dict] = []
    stale_since, last_poll, seq = None, None, 0
    stale_warned = False
    # Утренний контур: если к открытию ICE она молчит (выходная сессия
    # Мосбиржи или американский праздник), тишина длится весь день, и окна
    # всех инструментов продлеваются до вечера. Бэктест таких дней: какао
    # +0.344% на сделку в 2025 и +0.514% в 2026, кофе +0.350% в 2025.
    checked_ice = not MORNING
    # Минуту проверки берём из того же календаря, что и окна, а не зашитой
    # константой: 26.10.2026 после перевода часов в Европе открытие ICE уехало
    # с 11:45 на 12:45, проверка в 11:45 видела молчащую биржу и каждый будний
    # день включала режим тихого дня. Пять дней архив писался в часы открытой
    # ICE, где механизма нет. Плюс пять минут запаса на первую сделку.
    ice_check_min = min(leader_msk(a, today)[0] for a in ASSETS) + 5
    log(f"проверю ICE в {ice_check_min // 60}:{ice_check_min % 60:02d}")
    end_min = max(w[2] for w in win.values()) + 1

    while mins_now() < end_min:
        if mins_now() < start:
            time.sleep(POLL_SEC)
            continue
        now = datetime.now()
        if not checked_ice and mins_now() >= ice_check_min:
            trading = ice_is_trading(client)
            checked_ice = True
            if leader_closed(today):
                for a in ASSETS:
                    win[a][1], win[a][2] = 23 * 60 + 30, 23 * 60 + 44
                    FLAT_NOW[a] = win[a][2]
                end_min = 23 * 60 + 45
                log("Календарь подтверждает закрытие ICE; работаю до 23:44")
            else:
                log("ICE торгует - закрываю утренние окна по расписанию")
        if last_poll is not None and (now - last_poll).total_seconds() > GAP_LIMIT_SEC:
            gap = (now - last_poll).total_seconds() / 60
            n = sum(len(v) for v in cycles.values())
            if n:
                log(f"ПЕРЕРЫВ В НАБЛЮДЕНИИ {gap:.1f} мин, отбрасываю {n} циклов")
                for a in ASSETS:
                    for c in cycles[a]:
                        c["note"] = f"прервано: перерыв {gap:.1f} мин"
                        pending.append(close_row(c, None, now, "прервано"))
                    cycles[a] = []
        last_poll = now

        quotes = {}
        for a in ASSETS:
            try:
                quotes[a] = client.last_quote(symbols[a])["quote"]
            except FinamError as e:
                log(f"{a}: котировка недоступна: {str(e)[:100]}")
        if not quotes:
            time.sleep(POLL_SEC)
            continue

        age = min(quote_age(q) for q in quotes.values())
        if age > STALE_LIMIT_SEC:
            if stale_since is None:
                stale_since = now
                log(f"РЫНОК СТОИТ: котировке {age / 60:.0f} мин, новые слоты не ставлю")
            if (now - stale_since).total_seconds() > STALE_GIVEUP_MIN * 60 and not stale_warned:
                log("Рынок ещё не открылся или котировки устарели; жду в пределах окна, новые слоты запрещены")
                stale_warned = True
        else:
            if stale_since is not None:
                log("котировки снова обновляются, продолжаю")
            stale_since = None
            stale_warned = False

        for a in ASSETS:
            q = quotes.get(a)
            if q is None:
                continue
            if quote_age(q) > STALE_LIMIT_SEC:
                continue
            bid, ask, last = num(q, "bid"), num(q, "ask"), num(q, "last")
            alive = []
            for c in cycles[a]:
                done = poll_cycle(c, bid, ask, last, now)
                if done:
                    pending.append(done)
                else:
                    alive.append(c)
            cycles[a] = alive

            ready = (last_slot[a] is None
                     or (now - last_slot[a]).total_seconds() >= SLOT_MIN * 60)
            if (stale_since is None and ready and last and mins_now() < win[a][1]):
                tick = specs[a].tick
                c = {
                    "cycle_id": f"{now:%Y%m%d-%H%M%S}-{a[:2]}{seq:03d}", "mode": "shadow",
                    "day": str(today), "asset": a, "symbol": symbols[a],
                    "slot_at": now.isoformat(timespec="seconds"), "ref_price": last,
                    "level_up": round_away(last * (1 + OFFSET_PCT / 100), -1, tick),
                    "level_dn": round_away(last * (1 - OFFSET_PCT / 100), 1, tick),
                    "side": 0, "fill_at": None, "fill_price": None, "target": last,
                    "exit_at": None, "exit_price": None, "how": None, "note": "",
                    "_deadline": now + timedelta(minutes=WAIT_MIN),
                }
                cycles[a].append(c)
                seq += 1
                last_slot[a] = now
                log(f"{a}: слот {c['cycle_id']} - продажа {c['level_up']}, "
                    f"покупка {c['level_dn']} (цена {last})")

        if pending:
            append_journal(pending)
            for r in pending:
                if r["side"]:
                    log(f"{r['asset']}: {r['cycle_id']} {r['how']}, "
                        f"{r['fill_price']} -> {r['exit_price']}, "
                        f"итог {r['pnl_pct']:+.3f}% ({r['pnl_rub']:+.0f} руб)")
            pending = []
        time.sleep(POLL_SEC)

    now = datetime.now()
    rows = []
    for a in ASSETS:
        px = None
        try:
            q = client.last_quote(symbols[a])["quote"]
            px = num(q, "last") if quote_age(q) <= STALE_LIMIT_SEC else None
        except FinamError:
            pass
        for c in cycles[a]:
            fl = FLAT_NOW.get(a, 23 * 60 + 44)
            rows.append(close_row(c, px, now,
                                  f"по рынку в {fl // 60}:{fl % 60:02d}"
                                  if c["side"] else "не налили"))
    append_journal(pending + rows)
    log("сессия закончена")


def poll_cycle(c: dict, bid: float | None, ask: float | None, last: float | None,
               now: datetime) -> dict | None:
    """Возвращает строку журнала, если цикл закончился."""
    flat = FLAT_NOW.get(c.get("asset"), 23 * 60 + 44)
    if now.hour * 60 + now.minute >= flat:
        return close_row(c, last if c["side"] else None, now,
                         "по рынку в конце окна" if c["side"] else "не налили")
    if c["side"] == 0:
        if now >= c["_deadline"]:
            return close_row(c, None, now, "не налили")
        # налив лимитки: встречная цена прошла наш уровень
        if bid is not None and bid > c["level_up"]:
            c.update(side=-1, fill_price=c["level_up"], fill_at=now.isoformat(timespec="seconds"))
        elif ask is not None and ask < c["level_dn"]:
            c.update(side=1, fill_price=c["level_dn"], fill_at=now.isoformat(timespec="seconds"))
        return None
    # в позиции: ждём цену постановки (пассивная лимитка на цели)
    tgt = c["target"]
    if c["side"] < 0 and ask is not None and ask <= tgt:
        return close_row(c, tgt, now, "цель")
    if c["side"] > 0 and bid is not None and bid >= tgt:
        return close_row(c, tgt, now, "цель")
    flat = FLAT_NOW.get(c["asset"], 23 * 60 + 44)
    if mins_now() >= flat and last:
        return close_row(c, last, now, f"по рынку в {flat // 60}:{flat % 60:02d}")
    return None


def close_row(c: dict, exit_px: float | None, now: datetime, how: str) -> dict:
    row = {k: v for k, v in c.items() if not k.startswith("_")}
    row["how"] = how
    if c["side"] and exit_px:
        row["exit_at"] = now.isoformat(timespec="seconds")
        row["exit_price"] = exit_px
        row.update(money(c["asset"], c["side"], c["fill_price"], exit_px, how == "цель"))
    return row


# --------------------------------------------------------------------------
# восстановление архива по минутным барам
# --------------------------------------------------------------------------

def reconstruct(asset: str, bars: pd.DataFrame, d: date, have: set[str],
                now: datetime, quiet: bool = False, slot_minutes: list[int] | None = None) -> list[dict]:
    """quiet - ведущая биржа в этот день не торговала (выходная сессия
    Мосбиржи или праздник в США): тишина весь день, окно до вечера."""
    spec = SPECS[asset]
    day = bars[bars["begin"].dt.date == d].set_index("begin").sort_index()
    if day.empty:
        return []
    start, last_slot, flat_min = windows(asset, d)
    if quiet:
        last_slot, flat_min = 23 * 60 + 30, 23 * 60 + 44
    ice_close = start
    mins = day.index.hour * 60 + day.index.minute
    rows, seq = [], 0
    slots = range(ice_close, last_slot + 1, SLOT_MIN) if slot_minutes is None else sorted(set(slot_minutes))
    for slot in slots:
        if slot < ice_close or slot > last_slot:
            continue
        at = datetime.combine(d, datetime.min.time()) + timedelta(minutes=slot)
        if at + timedelta(minutes=WAIT_MIN) > now:
            break
        key = f"{asset}|{at:%Y-%m-%dT%H:%M}"
        if key in have:
            seq += 1
            continue
        prev = day[mins < slot]
        if prev.empty:
            continue
        ref = float(prev["close"].iloc[-1])
        up = round_away(ref * (1 + OFFSET_PCT / 100), -1, spec.tick)
        dn = round_away(ref * (1 - OFFSET_PCT / 100), 1, spec.tick)
        end = datetime.combine(d, datetime.min.time()) + timedelta(minutes=flat_min)
        # Do not publish a reconstructed cycle until its complete exit window exists.
        if end > now or day.index[-1] < end - timedelta(minutes=5):
            continue
        w = day[(mins >= slot) & (mins < min(slot + WAIT_MIN, flat_min))]
        if w.empty:
            continue
        hit_up = w[w["high"] >= up + DEPTH_TICKS * spec.tick]
        hit_dn = w[w["low"] <= dn - DEPTH_TICKS * spec.tick]
        t_up = hit_up.index[0] if not hit_up.empty else None
        t_dn = hit_dn.index[0] if not hit_dn.empty else None
        row = {c: None for c in COLUMNS}
        row.update({"cycle_id": f"{at:%Y%m%d-%H%M%S}-R{asset[:2]}{seq:03d}",
                    "mode": "reconstructed", "day": str(d), "asset": asset,
                    "symbol": f"{day['secid'].iloc[-1]}@RTSX",
                    "slot_at": at.isoformat(timespec="seconds"), "ref_price": ref,
                    "level_up": up, "level_dn": dn, "side": 0, "target": ref,
                    "how": "не налили",
                    "note": "восстановлено по барам: налив = проход 2 тика"})
        seq += 1
        if t_up is None and t_dn is None:
            rows.append(row)
            continue
        if t_up is not None and t_dn is not None and t_up == t_dn:
            continue                                   # обе стороны в одну минуту
        side = -1 if (t_dn is None or (t_up is not None and t_up < t_dn)) else 1
        ft = t_up if side < 0 else t_dn
        entry = up if side < 0 else dn
        after = day[(day.index > ft) & (day.index <= end)]
        tgt_hit = after[(after["low"] <= ref - DEPTH_TICKS * spec.tick) if side < 0
                        else (after["high"] >= ref + DEPTH_TICKS * spec.tick)]
        if not tgt_hit.empty:
            exit_px, how, et = ref, "цель", tgt_hit.index[0]
        else:
            tail = day[day.index <= end]
            if tail.empty:
                continue
            exit_px, how, et = (float(tail["close"].iloc[-1]),
                                f"по рынку в {flat_min // 60}:{flat_min % 60:02d}",
                                tail.index[-1])
        row.update({"side": side, "fill_at": ft.isoformat(timespec="seconds"),
                    "fill_price": entry, "exit_at": et.isoformat(timespec="seconds"),
                    "exit_price": exit_px, "how": how,
                    **money(asset, side, entry, exit_px, how == "цель")})
        rows.append(row)
    return rows


def cmd_backfill() -> None:
    dry = "--dry-run" in sys.argv
    start = date.fromisoformat(START_MARK.read_text(encoding="utf-8").strip())
    now = datetime.now()
    j = pd.read_csv(JOURNAL) if JOURNAL.exists() else pd.DataFrame(columns=COLUMNS)
    have = set()
    if not j.empty:
        have = {f"{a}|{str(s)[:16]}" for a, s in zip(j["asset"], j["slot_at"])}
    added = []
    for asset in ASSETS:
        bars = strategy.front_contract_bars(asset, days=(date.today() - start).days + 5)
        days = sorted(d for d in bars["begin"].dt.date.unique() if start <= d <= date.today())
        for d in days:
            try:
                added += reconstruct(asset, bars, d, have, now, MORNING and leader_closed(d))
            except CalendarUnavailable as e:
                log(f"Архив НЕ восстановлен за {d}/{asset}: {e}")
        n = len([r for r in added if r["asset"] == asset])
        print(f"{asset}: восстановлено слотов {n}, из них с наливом "
              f"{len([r for r in added if r['asset'] == asset and r['side']])}")
    if added and not dry:
        append_journal(added)
        print("записано")
    elif dry:
        print("пробный прогон, ничего не записано")


# --------------------------------------------------------------------------
# отчёты
# --------------------------------------------------------------------------

def cmd_report() -> None:
    if not JOURNAL.exists():
        sys.exit("журнала ещё нет")
    j = pd.read_csv(JOURNAL)
    if "--include-legacy" not in sys.argv:
        if "rules_version" not in j:
            print("Все записи относятся к прежним правилам. Для архива: --include-legacy")
            return
        old_count = int(j["rules_version"].ne(RULES_VERSION).sum())
        j = j[j["rules_version"] == RULES_VERSION]
        print(f"Старые правила исключены: {old_count} слотов")
    print("Суммы перекрывающихся циклов не являются доходностью счёта.")
    j = j[~j["note"].astype(str).str.startswith("прервано")]
    print(f"{VARIANT}. Слотов {len(j)}, с наливом {int((j['side'] != 0).sum())}, "
          f"дней {j['day'].nunique()} ({j['day'].min()}..{j['day'].max()})")
    t = j[(j["side"] != 0) & j["pnl_pct"].notna()]
    if t.empty:
        print("сделок пока нет")
        return
    for asset, g in t.groupby("asset"):
        live = g[g["mode"] != "reconstructed"]
        print(f"\n{SPECS[asset].name}: сделок {len(g)} (живых {len(live)}), "
              f"итог {g['pnl_pct'].sum():+.2f}%, на сделку {g['pnl_pct'].mean():+.3f}%, "
              f"прибыльных {(g['pnl_pct'] > 0).mean() * 100:.0f}%")
        print("   выходы: " + ", ".join(f"{k}: {v}" for k, v in g["how"].value_counts().items()))
        by_day = g.groupby("day")["pnl_pct"].agg(["size", "sum"])
        for day, r in by_day.iterrows():
            print(f"   {day}: сделок {int(r['size'])}, {r['sum']:+.3f}%")


def cmd_status() -> None:
    today = str(date.today())
    print(f"сейчас {datetime.now():%H:%M:%S}; окна сегодня: " + ", ".join(
        f"{a} {windows(a, date.today())[0] // 60}:{windows(a, date.today())[0] % 60:02d}-"
        f"{windows(a, date.today())[1] // 60}:{windows(a, date.today())[1] % 60:02d}"
        for a in ASSETS))
    if not JOURNAL.exists():
        print("журнала ещё нет")
        return
    j = pd.read_csv(JOURNAL)
    d = j[j["day"] == today]
    print(f"сегодня слотов {len(d)}, наливов {int((d['side'] != 0).sum()) if len(d) else 0}")
    if len(d):
        print(d.tail(5)[["cycle_id", "asset", "ref_price", "level_up", "level_dn",
                         "side", "how", "pnl_pct"]].to_string(index=False))


# --------------------------------------------------------------------------
# живой режим: настоящие заявки
# --------------------------------------------------------------------------

def cmd_live() -> None:
    """Живой контур ТИШИНЫ (и ЗАКАТА с теми же правилами).

        python scripts/dusk_live.py live --live --morning [--asset COCOA]

    Отличия от теневого режима - намеренные и в сторону осторожности:
      один инструмент (по умолчанию какао), один контракт, ОДНА пара заявок
      за раз. В тени циклы идут внахлёст, и это правильно для статистики, но
      деньгами так рисковать незачем: в бэктесте счёт "один контракт" и был
      основной мерой (какао +0.315% на сделку, кофе +0.391%).

    Что делает цикл:
      1. ставит ДВЕ лимитные заявки: покупку на 1% ниже и продажу на 1% выше;
      2. как только одну налили - вторую снимает и ставит пассивный выход
         на цене постановки;
      3. не налили за час - снимает обе и ждёт следующего слота;
      4. в конце окна снимает всё и закрывает позицию по рынку.

    Ночевать с позицией нельзя: flatten() вызывается и при выходе по
    исключению, и по Ctrl+C.
    """
    if "--live" not in sys.argv:
        sys.exit("живой режим требует флага --live")
    from src.live_exec import STOP_FILE, Broker, LiveBlocked

    asset = (sys.argv[sys.argv.index("--asset") + 1].upper()
             if "--asset" in sys.argv else "COCOA")
    if asset not in ASSETS:
        sys.exit(f"{asset} не торгуется этим вариантом: {', '.join(ASSETS)}")
    spec, today = SPECS[asset], date.today()
    start, last_slot, flat = windows(asset, today)

    acct = (sys.argv[sys.argv.index("--account") + 1]
            if "--account" in sys.argv else None)
    try:
        br = Broker(f"dusk{SFX or '_evening'}_{asset.lower()}", log, qty=QTY, account_id=acct)
    except LiveBlocked as e:
        sys.exit(f"живой режим не разрешён: {e}")

    symbol = front_symbol(asset)
    log(f"[{VARIANT}] ЖИВОЙ РЕЖИМ. {asset} {symbol}, окно "
        f"{start // 60}:{start % 60:02d}-{last_slot // 60}:{last_slot % 60:02d}, "
        f"выход {flat // 60}:{flat % 60:02d}, отступ {OFFSET_PCT}%, один контракт.")
    try:                                      # счёт должен быть пустым
        br.assert_flat([symbol], flatten="--flatten-start" in sys.argv)
    except LiveBlocked as e:
        sys.exit(f"старт отменён: {e}")

    cyc = None                                # активная пара заявок или позиция
    last_slot_at = None
    try:
        while mins_now() <= flat:
            now = datetime.now()
            if STOP_FILE.exists() or br.blocked():
                log("Остановка: закрываю позицию и выхожу")
                break
            if mins_now() < start:
                time.sleep(POLL_SEC)
                continue
            try:
                q = br.client.last_quote(symbol)["quote"]
            except FinamError as e:
                log(f"котировка недоступна: {str(e)[:90]}")
                time.sleep(POLL_SEC)
                continue
            if quote_age(q) > STALE_LIMIT_SEC:
                time.sleep(POLL_SEC)
                continue
            last = num(q, "last")
            if last is None:
                time.sleep(POLL_SEC)
                continue

            # --- конец окна или аварийный файл-стоп: закрываемся немедленно
            if mins_now() >= flat:
                break
            if STOP_FILE.exists():
                log("найден файл-стоп - закрываю позицию и выхожу")
                break

            # --- ведём открытый цикл
            if cyc is not None:
                cyc = live_step(br, cyc, symbol, spec, now)
                if cyc is None:
                    log("цикл закрыт, жду следующий слот")

            # --- ставим новую пару заявок
            ready = (last_slot_at is None
                     or (now - last_slot_at).total_seconds() >= SLOT_MIN * 60)
            why = br.blocked()
            if cyc is None and ready and mins_now() < last_slot:
                if why:
                    log(f"новые заявки не ставлю: {why}")
                    time.sleep(POLL_SEC)
                    continue
                br.assert_flat([symbol])
                if quote_age(q) > STALE_LIMIT_SEC:
                    time.sleep(POLL_SEC)
                    continue
                up = round_away(last * (1 + OFFSET_PCT / 100), -1, spec.tick)
                dn = round_away(last * (1 - OFFSET_PCT / 100), 1, spec.tick)
                oid_up = br.limit(symbol, -1, up)
                oid_dn = br.limit(symbol, +1, dn)
                if not oid_up and not oid_dn:
                    time.sleep(POLL_SEC)
                    continue
                cyc = {"ref": last, "up": up, "dn": dn, "oid_up": oid_up,
                       "oid_dn": oid_dn, "deadline": now + timedelta(minutes=WAIT_MIN),
                       "side": 0, "entry": None, "exit_oid": None,
                       "opened_at": now.isoformat(timespec="seconds")}
                last_slot_at = now
                log(f"слот: продажа {up}, покупка {dn} (цена {last}), ждём {WAIT_MIN} мин")
            time.sleep(POLL_SEC)
    finally:
        # Этот блок обязан отработать при любом исходе, включая Ctrl+C и обрыв
        # связи: позиция не должна остаться ночевать. Поэтому всё внутри -
        # под своими try, чтобы сбой записи не помешал закрытию.
        log("конец окна - снимаю заявки и закрываю позицию")
        try:
            exits = br.flatten([symbol])
            if cyc and cyc.get("side") and cyc.get("entry"):
                fills = exits.get(symbol, [])
                if len(fills) != 1:
                    raise LiveBlocked("Подтверждённый выход отсутствует; PnL не записан")
                live_record(br, cyc, asset, symbol, fills[0][0], "по рынку в конце окна")
        except Exception as e:                       # noqa: BLE001
            log(f"ЗАКРЫТЬ НЕ УДАЛОСЬ: {type(e).__name__} {str(e)[:90]} — "
                f"ПРОВЕРЬ ПОЗИЦИЮ В ТЕРМИНАЛЕ")
            raise
        finally:
            br.close()
        log("живая сессия закончена")


def live_step(br, cyc: dict, symbol: str, spec, now: datetime) -> dict | None:
    """Один шаг живого цикла. Возвращает цикл или None, если он закрыт."""
    # 1. ждём налива одной из двух заявок
    if cyc["side"] == 0:
        fills = [(oid, side, br.fill_of(oid)) for oid, side in
                 ((cyc["oid_up"], -1), (cyc["oid_dn"], +1))]
        if sum(got is not None for _, _, got in fills) > 1:
            raise RuntimeError("Исполнились обе стороны; прекращаю цикл и сверяю позицию")
        for oid, side, got in fills:
            if not got:
                continue
            px, when = got
            cyc.update(side=side, entry=px, fill_at=when.isoformat(timespec="seconds"))
            other = cyc["oid_dn"] if side < 0 else cyc["oid_up"]
            br.cancel(other)
            if br.fill_of(other) is not None:
                raise RuntimeError("Вторая сторона исполнилась во время отмены")
            if br.reconcile([symbol]).get(symbol) != side * QTY:
                raise RuntimeError("Фактическая позиция не совпала с исполнением")
            log(f"НАЛИЛИ {'продажу' if side < 0 else 'покупку'} по {px}; "
                f"ставлю выход на {cyc['ref']}")
            target = round(cyc["ref"] / spec.tick) * spec.tick
            cyc["exit_oid"] = br.limit(symbol, -side, target, closing=True)
            return cyc
        if now > cyc["deadline"]:
            br.cancel(cyc["oid_up"])
            br.cancel(cyc["oid_dn"])
            log(f"не налили за {WAIT_MIN} мин - заявки сняты")
            return None
        return cyc

    # 2. в позиции: ждём исполнения выхода по цели
    got = br.fill_of(cyc["exit_oid"])
    if got:
        px, _ = got
        live_record(br, cyc, None, symbol, px, "цель")
        return None
    return cyc


def live_record(br, cyc: dict, asset: str | None, symbol: str, exit_px: float,
                how: str) -> None:
    """Записать живую сделку в журнал и в дневной счётчик убытка."""
    asset = asset or next(a for a in ASSETS if symbol.startswith(SPECS[a].prefix))
    spec = SPECS[asset]
    side, entry = cyc["side"], cyc["entry"]
    gross = side * (exit_px - entry) * spec.point_value * QTY
    cost = (spec.side_cost(entry, maker=True) + spec.side_cost(exit_px, maker=how == "цель")) * QTY
    pnl = gross - cost
    br.add_realized(pnl)
    row = {c: None for c in COLUMNS}
    row.update({"cycle_id": f"{datetime.now():%Y%m%d-%H%M%S}-LIVE", "mode": "live",
                "day": str(date.today()), "asset": asset, "symbol": symbol,
                "slot_at": cyc["opened_at"], "ref_price": cyc["ref"],
                "level_up": cyc["up"], "level_dn": cyc["dn"], "side": side,
                "fill_at": cyc.get("fill_at"), "fill_price": entry,
                "target": cyc["ref"], "exit_at": datetime.now().isoformat(timespec="seconds"),
                "exit_price": exit_px, "how": how, "gross_rub": round(gross, 2),
                "cost_rub": round(cost, 2), "pnl_rub": round(pnl, 2),
                "pnl_pct": round(pnl / (entry * spec.point_value * QTY) * 100, 4),
                "note": "ЖИВАЯ СДЕЛКА"})
    row["rules_version"] = RULES_VERSION
    append_csv(DATA / f"live_dusk{SFX}_journal.csv", [row], COLUMNS,
               ["cycle_id"], ["slot_at"])
    log(f"ЖИВАЯ СДЕЛКА: {entry} -> {exit_px} ({how}), "
        f"{row['pnl_pct']:+.3f}% ({pnl:+.0f} руб)")


COMMANDS = {"session": cmd_session, "live": cmd_live,
            "backfill": cmd_backfill, "report": cmd_report,
            "status": cmd_status}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd not in COMMANDS:
        sys.exit(f"команды: {', '.join(COMMANDS)}")
    COMMANDS[cmd]()
