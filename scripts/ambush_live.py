"""СТРАТЕГИЯ «ЗАСАДА». ЖИВОЙ ТЕСТ

ЖИВОЙ ТЕСТ ВТОРОЙ СТРАТЕГИИ: пассивный вход с отступом.

К утренней стратегии отношения не имеет, это отдельный контур. Правило:
выставляем лимитную заявку на 0.4% от текущей цены, ждём налива до 60 минут,
при наливе держим 60 минут и выходим.

ЧТО ИМЕННО ПРОВЕРЯЕМ

Бэктест дал эффект без тренда +0.191% на сделку по какао (t=+7.99), и он
выживает после замеренных издержек 0.0840% за круг. Но всё держится на одном
недоказуемом по барам допущении: «если цена прошла наш уровень на тик, нас
налили». Чувствительность к этому допущению убийственная:

    проход 1 тик   +0.191%      проход 5 тиков  +0.123%
    проход 3 тика  +0.159%      проход 10 тиков +0.040%  (шум)

В реальности заявка стоит в ОЧЕРЕДИ. Пока цена не съест всё, что стоит на
уровне впереди нас, налива нет. Барные данные про очередь не знают ничего.
Стакан - знает. Поэтому тест меряет не доходность, а МЕХАНИКУ ИСПОЛНЕНИЯ.

ДВА РЕЖИМА

  shadow (по умолчанию, ТОЛЬКО ЧТЕНИЕ) - заявки не отправляются. Каждый цикл
      записывает: сколько контрактов стояло впереди нас на нашем уровне,
      дошла ли цена, насколько глубоко прошла, сколько объёма прошло через
      уровень. По каждому критерию налива считается своя цена выхода.
      Работает с обычным токеном на просмотр и нужен уже сейчас.

  live - то же самое, но заявки уходят на биржу. Требует ТРЁХ независимых
      разрешений (см. ниже) и токена с правом торговли. Один контракт.

Теневой режим отвечает на вопрос «налили бы нас», живой - на вопрос «сколько
это стоило», потому что комиссию за ПАССИВНОЕ исполнение узнать больше неоткуда:
в истории счёта нет ни одной пассивной сделки, все были по рынку.

ВАЖНО ПРО СТАТИСТИКУ. В теневом режиме циклы идут внахлёст (позиции-то нет),
поэтому наблюдения зависимы. Эти данные годятся для замера механики исполнения
и НЕ годятся для повторной оценки величины эффекта - она уже оценена на
2 062 независимых наблюдениях в бэктесте.

    python scripts/ambush_live.py session    прогнать сессию (теневой режим)
    python scripts/ambush_live.py status     что происходит сейчас
    python scripts/ambush_live.py report     сводка по журналу
    python scripts/ambush_live.py fees       фактическая комиссия за дни теста
    python scripts/ambush_live.py selftest   проверка связи и разбора стакана
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import iss, strategy  # noqa: E402
from src import ambush_exec as ex  # noqa: E402
from src.finam import FinamClient, FinamError  # noqa: E402
from src.specs import SPECS  # noqa: E402

# --- параметры стратегии (те же, что в бэктесте) ---------------------------
ASSET = "COCOA"
QTY = 1
OFFSET_PCT = 0.4          # отступ заявки от цены, % от цены
WAIT_MIN = 60             # сколько ждём налива
HOLD_MIN = 60             # сколько держим после налива
SESSION = (11 * 60 + 45, 20 * 60 + 30)   # окно, когда ICE открыт

# --- параметры прогона -----------------------------------------------------
POLL_SEC = 20             # как часто опрашиваем котировки и стакан
NEW_CYCLE_MIN = 5         # как часто открываем новый цикл в теневом режиме
MAX_PARALLEL = 24         # сколько теневых циклов держим одновременно

# Ноутбук засыпает от закрытой крышки, и процесс при этом не умирает - он
# замирает и продолжает, будто ничего не было. Цикл за время сна "состарится",
# в ленте цен окажется дыра, и цена выхода будет взята не из того момента.
# Поэтому перерыв между опросами длиннее этого порога считаем разрывом
# наблюдения и выбрасываем все открытые циклы, а не делаем вид, что данные
# непрерывны.
GAP_LIMIT_SEC = POLL_SEC * 4

# Таймер поднимает сессию каждый день, но биржа работает не каждый. В субботу
# 12.09.2026 сессия открыла 34 цикла по ЗАМЕРШЕЙ цене 503.6 с пустым стаканом,
# и каждый из них попал бы в статистику как "не налили" - то есть испортил бы
# ровно ту цифру, ради которой тест и делается.
# Признак надёжный: у котировки есть своя отметка времени. В торгах ей секунды,
# в выходной - часы (в ту субботу 881 минута).
STALE_LIMIT_SEC = 15 * 60      # котировка старше - рынок стоит
STALE_GIVEUP_MIN = 20          # столько ждём, потом закрываем сессию

# критерии налива: насколько глубоко цена должна пройти уровень, в тиках
DEPTHS = {"touch": 0, "t1": 1, "t3": 3, "t5": 5, "t10": 10}

# ДВА ВАРИАНТА ОДНОГО КОНТУРА, тестируются НЕЗАВИСИМО и пишут в разные файлы.
#
#   ЗАСАДА             - стороны чередуются механически, сигнала нет.
#   ЗАСАДА НА РАССВЕТЕ - доли сторон смещены 3:1 в сторону сигнала РАССВЕТА,
#                        когда |z| выше порога. Проверено на 4 068 наливах:
#                        выигрыш +0.0145% на сделку, перестановочный тест
#                        p=0.030. Но корреляция с РАССВЕТОМ растёт с -0.02
#                        до +0.65, поэтому это ОТДЕЛЬНАЯ стратегия, а не
#                        правка существующей.
DAWN = "--dawn" in sys.argv
# ЗАСАДА ПО ШКАЛЕ (17.09.2026): доля сторон растёт вместе с |z|, без порога:
#   |z|>1 6:1, >0.75 5:1, >0.5 4:1, >0.25 3:1, >0 2:1, в сторону сигнала.
# Бэктест 4 068 наливов: +0.0216% на сделку к 1:1 (3:1 при 0.75 даёт +0.0146%),
# но перестановочный тест p=0.08 против p=0.03 у 3:1 - слабые уровни шкалы
# добавляют шум: в корзине 0.25..0.5 сделка по сигналу ХУЖЕ сделки против.
SCALE = "--scale" in sys.argv
# ЗАСАДА С ФИЛЬТРОМ (17.09.2026): стороны чередуются как у обычной ЗАСАДЫ, но
# заявка ставится только если за прошедший час цена сдвинулась больше чем на
# MOVE_MIN_PCT. Бэктест 4 116 наливов, квинтили движения за час:
#   0.00-0.22% -0.003%   0.22-0.48% -0.012%   0.48-0.81% +0.171%
#   0.81-1.33% +0.124%   1.33-7.98% +0.197%   (в обеих половинах)
# После спокойного часа прокол уровня - обычно настоящее движение, после
# активного - шум, который откатывается.
FILTER = "--filter" in sys.argv
# ЗАСАДА ПО ШКАЛЕ 11:45 (18.09.2026): та же шкала, но z по дрейфу 07:00 -> 11:44
# вместо 07:00 -> 10:59 - сессия начинается в 11:45, и шкала видит всё утро.
# Бэктест 572 дня (scripts/research_ambush_scale1145.py) эту идею НЕ
# подтвердил: к 1:1 +0.16% в день (p=0.38) против +0.88% (p=0.05) у z на
# 11:00. Запущена теневым тестом по решению пользователя.
SCALE_LATE = "--scale-late" in sys.argv
if sum((DAWN, SCALE, SCALE_LATE, FILTER)) > 1:
    sys.exit("--dawn, --scale, --scale-late и --filter - разные стратегии, укажи одну")
MOVE_MIN_PCT = 0.5
MOVE_WINDOW_MIN = 60
VARIANT = ("ЗАСАДА НА РАССВЕТЕ" if DAWN else "ЗАСАДА ПО ШКАЛЕ" if SCALE
           else "ЗАСАДА ПО ШКАЛЕ 11:45" if SCALE_LATE
           else "ЗАСАДА С ФИЛЬТРОМ" if FILTER else "ЗАСАДА")
_sfx = ("_dawn" if DAWN else "_scale" if SCALE else "_scale_late" if SCALE_LATE
        else "_filter" if FILTER else "")
Z_THRESHOLD = 0.75        # ниже порога стороны чередуются как в обычной ЗАСАДЕ
Z_RATIO = 4               # 3 сделки в сторону сигнала на 1 против
# минута среза дрейфа для z: бар с этой минутой в расчёт не входит
Z_CUT = 11 * 60 + 45 if SCALE_LATE else 11 * 60

STATE = ROOT / "data" / f"ambush{_sfx}_state.json"
JOURNAL = ROOT / "data" / f"ambush{_sfx}_journal.csv"
LOG = ROOT / "data" / f"ambush{_sfx}.log"

COLUMNS = (["cycle_id", "mode", "day", "symbol", "side", "opened_at",
            "ref_price", "limit_price", "queue_ahead", "bid_open", "ask_open",
            "touched", "max_pen_ticks", "vol_through"]
           + [f"fill_{k}_at" for k in DEPTHS] + ["fill_queue_at", "fill_cross_at"]
           + [f"exit_px_{k}" for k in DEPTHS] + ["exit_px_queue", "exit_px_cross"]
           + ["move60_pct"]
           + ["real_order_id", "real_fill_px", "real_fill_at",
              "real_exit_px", "real_exit_at", "closed_at", "note"])


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except PermissionError:
        pass          # файл держит обёртка run_*.cmd - не повод падать


def read_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def write_state(s: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")


def append_journal(rows: list[dict]) -> None:
    if not rows:
        return
    old = pd.read_csv(JOURNAL) if JOURNAL.exists() else pd.DataFrame(columns=COLUMNS)
    df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    df.reindex(columns=COLUMNS).to_csv(JOURNAL, index=False)


def num(d: dict, field: str) -> float | None:
    v = d.get(field)
    return float(v["value"]) if isinstance(v, dict) and v.get("value") else None


def scale_ratio(z: float | None) -> int:
    """Сколько сделок в сторону сигнала на одну против для ЗАСАДЫ ПО ШКАЛЕ."""
    if z is None:
        return 1
    az = abs(z)
    for bound, ratio in ((1.0, 6), (0.75, 5), (0.5, 4), (0.25, 3), (0.0, 2)):
        if az > bound:
            return ratio
    return 1


def pick_side(seq: int, z: float | None) -> int:
    """Сторона очередного цикла.

    ЗАСАДА: чередование, сигнала нет.
    ЗАСАДА НА РАССВЕТЕ: при |z| > порога три цикла в сторону сигнала на один
    против. z<0 значит утром упало и РАССВЕТ ждёт отката ВВЕРХ - favored
    покупка.
    """
    if SCALE or SCALE_LATE:
        r = scale_ratio(z)
        if r == 1:
            return -1 if seq % 2 == 0 else 1
        favored = 1 if z < 0 else -1
        return favored if seq % (r + 1) != r else -favored
    if not DAWN or z is None or abs(z) <= Z_THRESHOLD:
        return -1 if seq % 2 == 0 else 1
    favored = 1 if z < 0 else -1
    return favored if seq % Z_RATIO != Z_RATIO - 1 else -favored


_bars_cache: dict = {"at": None, "bars": None}


def move_last_hour(symbol: str, last_px: float) -> float | None:
    """|изменение цены| за прошедший час, %. Нужно ЗАСАДЕ С ФИЛЬТРОМ.

    Цена часовой давности берётся из минутных баров ISS за сегодня: своей
    ленты котировок в 11:45 ещё нет. Бары кэшируются на минуту. Если данных
    нет, возвращается None, и заявка не ставится - в сомнении не торгуем.
    """
    now = datetime.now()
    c = _bars_cache
    try:
        if c["at"] is None or (now - c["at"]).total_seconds() > 60:
            secid = symbol.split("@")[0]
            c["bars"] = iss.candles(secid, str(now.date()), str(now.date()), iss.M1)
            c["at"] = now
        b = c["bars"]
        if b is None or b.empty:
            return None
        ago = b[b["begin"] <= now - timedelta(minutes=MOVE_WINDOW_MIN)]
        if ago.empty:
            return None
        return abs(last_px / float(ago["close"].iloc[-1]) - 1) * 100
    except Exception as e:                      # noqa: BLE001
        log(f"цена часовой давности недоступна: {type(e).__name__}")
        return None


def quote_age(q: dict) -> float:
    """Сколько секунд назад биржа обновила котировку."""
    ts = q.get("timestamp")
    if not ts:
        return 0.0
    t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - t).total_seconds()


def mins_now() -> int:
    n = datetime.now()
    return n.hour * 60 + n.minute


def front_symbol(asset: str) -> str:
    """Фронтальный контракт на сегодня. При недоступности ISS берём символ из
    состояния: контракт меняется раз в квартал, вчерашний почти всегда верен."""
    try:
        best, best_vol = None, -1.0
        today = date.today()
        for secid in iss.live_contracts(asset)["SECID"].tolist():
            bars = iss.candles(secid, str(today - timedelta(days=3)), str(today), iss.D1)
            vol = float(bars["volume"].tail(3).sum()) if not bars.empty else 0.0
            if vol > best_vol:
                best, best_vol = secid, vol
        if best:
            return f"{best}@RTSX"
    except Exception as e:                      # noqa: BLE001
        log(f"ISS недоступен ({type(e).__name__}), символ берём из состояния")
    prev = read_state().get("symbol")
    if not prev:
        raise RuntimeError("не удалось определить фронтальный контракт")
    return prev


def book_sizes(client: FinamClient, symbol: str) -> tuple[dict, dict]:
    """Стакан как две таблицы {цена: объём}: заявки на покупку и на продажу."""
    rows = client.orderbook(symbol)["orderbook"]["rows"]
    bids, asks = {}, {}
    for r in rows:
        p = float(r["price"]["value"])
        if "buy_size" in r:
            bids[round(p, 4)] = float(r["buy_size"]["value"])
        if "sell_size" in r:
            asks[round(p, 4)] = float(r["sell_size"]["value"])
    return bids, asks


def round_away(price: float, side: int, tick: float) -> float:
    """Округляем уровень ОТ рынка: продажу вверх, покупку вниз. Так заявка
    заведомо не окажется ближе к рынку, чем задумано - ошибка в консервативную
    сторону."""
    steps = price / tick
    n = -(-steps // 1) if side < 0 else steps // 1
    return round(n * tick, 6)


def open_cycle(client: FinamClient, symbol: str, side: int, spec, mode: str,
               seq: int) -> dict | None:
    q = client.last_quote(symbol)["quote"]
    ref = num(q, "last") or num(q, "close")
    if not ref:
        return None
    limit = round_away(ref * (1 - side * OFFSET_PCT / 100), side, spec.tick)
    bids, asks = book_sizes(client, symbol)
    queue = (asks if side < 0 else bids).get(round(limit, 4), 0.0)

    now = datetime.now()
    cyc = {
        "cycle_id": f"{now:%Y%m%d-%H%M%S}-{seq:03d}", "mode": mode, "day": str(now.date()),
        "symbol": symbol, "side": side, "opened_at": now.isoformat(timespec="seconds"),
        "ref_price": ref, "limit_price": limit, "queue_ahead": queue,
        "bid_open": num(q, "bid"), "ask_open": num(q, "ask"),
        "touched": 0, "max_pen_ticks": -999.0, "vol_through": 0.0,
        "real_order_id": None, "real_fill_px": None, "real_fill_at": None,
        "real_exit_px": None, "real_exit_at": None, "closed_at": None, "note": "",
        "_deadline": now + timedelta(minutes=WAIT_MIN),
        "_end": now + timedelta(minutes=WAIT_MIN + HOLD_MIN),
        "_vol_prev": num(q, "volume"),
    }
    for k in list(DEPTHS) + ["queue", "cross"]:
        cyc[f"fill_{k}_at"] = None
    return cyc


def poll_cycle(cyc: dict, q: dict, spec, now: datetime) -> None:
    last, bid, ask = num(q, "last"), num(q, "bid"), num(q, "ask")
    if last is None:
        return
    side, limit, tick = cyc["side"], cyc["limit_price"], spec.tick
    pen = (last - limit) / tick if side < 0 else (limit - last) / tick
    crossed = (bid is not None and bid > limit) if side < 0 else \
              (ask is not None and ask < limit)

    cyc["max_pen_ticks"] = max(cyc["max_pen_ticks"], pen)
    vol = num(q, "volume")
    if pen >= 0:
        cyc["touched"] = 1
        # ОЦЕНКА СВЕРХУ: объём в котировке дневной и по всем ценам, а не только
        # по нашему уровню. Пока цена стоит на уровне или за ним, засчитываем
        # весь прирост. Значит критерий "queue" срабатывает РАНЬШЕ, чем налили
        # бы на самом деле, и его надо читать как оптимистичную границу.
        if vol is not None and cyc["_vol_prev"] is not None:
            cyc["vol_through"] += max(0.0, vol - cyc["_vol_prev"])
    cyc["_vol_prev"] = vol

    if now > cyc["_deadline"]:       # окно ожидания истекло, наливы не считаем
        return
    stamp = now.isoformat(timespec="seconds")
    for k, d in DEPTHS.items():
        if cyc[f"fill_{k}_at"] is None and pen >= d:
            cyc[f"fill_{k}_at"] = stamp
    if cyc["fill_queue_at"] is None and cyc["vol_through"] > cyc["queue_ahead"]:
        cyc["fill_queue_at"] = stamp
    if cyc["fill_cross_at"] is None and crossed:
        cyc["fill_cross_at"] = stamp


def price_at(tape: list[tuple[datetime, float]], target: datetime) -> float | None:
    """Первая котировка не раньше указанного момента."""
    for t, p in tape:
        if t >= target:
            return p
    return tape[-1][1] if tape else None


def close_cycle(cyc: dict, tape: list, now: datetime) -> dict:
    """Считаем цену выхода для каждого критерия налива и готовим строку."""
    for k in list(DEPTHS) + ["queue", "cross"]:
        at = cyc.get(f"fill_{k}_at")
        cyc[f"exit_px_{k}"] = None if at is None else price_at(
            tape, datetime.fromisoformat(at) + timedelta(minutes=HOLD_MIN))
    cyc["closed_at"] = now.isoformat(timespec="seconds")
    if cyc["max_pen_ticks"] <= -999.0:
        cyc["max_pen_ticks"] = None
    return {k: v for k, v in cyc.items() if not k.startswith("_")}


# --------------------------------------------------------------------------
# КОМАНДЫ
# --------------------------------------------------------------------------

def cmd_session(argv: list[str]) -> None:
    live = "--live" in argv
    mode = "live" if live else "shadow"
    if live:
        ex.check_gates()                       # второе из трёх разрешений

    client = FinamClient(allow_trading=live)   # третье: право у самого токена
    account_id = client.session_details()["account_ids"][0] if live else None
    spec = SPECS[ASSET]
    symbol = front_symbol(ASSET)
    st = read_state()
    st["symbol"] = symbol
    write_state(st)

    z_today = None
    if DAWN or SCALE or SCALE_LATE:
        if SCALE_LATE:
            # бар 11:44 закрывается в 11:44:59; 20 секунд запаса на его
            # появление у Финама - как у входа РАССВЕТА в 11:00:20
            ready = datetime.combine(date.today(), datetime.min.time()) \
                + timedelta(minutes=Z_CUT, seconds=20)
            if datetime.now() < ready:
                log(f"жду бар {Z_CUT // 60}:{Z_CUT % 60 - 1:02d} для z - до {ready:%H:%M:%S}")
                time.sleep((ready - datetime.now()).total_seconds())
        try:
            z_today = float(strategy.compute(ASSET, cut_min=Z_CUT).z)
            if SCALE or SCALE_LATE:
                r = scale_ratio(z_today)
                fav, oth = ("покупок", "продажа") if z_today < 0 else ("продаж", "покупка")
                how = "1:1" if r == 1 else f"{r} {fav} : 1 {oth}"
            elif abs(z_today) <= Z_THRESHOLD:
                how = f"|z| <= {Z_THRESHOLD}, стороны чередуются 1:1"
            else:
                how = ("3 покупки : 1 продажа" if z_today < 0
                       else "3 продажи : 1 покупка")
            log(f"z дня = {z_today:+.3f}  →  {how}")
        except (RuntimeError, FinamError) as e:
            log(f"z не посчитан ({e}) — работаю чередованием 1:1")

    max_par = 1 if live else MAX_PARALLEL
    log(f"[{VARIANT}] режим={mode} инструмент={symbol} контрактов={QTY} отступ={OFFSET_PCT}% "
        f"ожидание={WAIT_MIN}м удержание={HOLD_MIN}м одновременно={max_par}")
    log("ЗАЯВКИ БУДУТ ОТПРАВЛЕНЫ НА БИРЖУ" if live
        else "теневой режим: наружу не уйдёт ни одной заявки")

    tape: list[tuple[datetime, float]] = []
    cycles: list[dict] = []
    pending: list[dict] = []
    seq, last_open, last_poll = 0, None, None
    stale_since = None
    stop_opening = SESSION[1] - (WAIT_MIN + HOLD_MIN)

    while mins_now() < SESSION[1]:
        if mins_now() < SESSION[0]:
            time.sleep(POLL_SEC)
            continue
        try:
            q = client.last_quote(symbol)["quote"]
        except FinamError as e:
            log(f"котировка недоступна: {str(e)[:120]}")
            time.sleep(POLL_SEC)
            continue

        now = datetime.now()
        age = quote_age(q)
        if age > STALE_LIMIT_SEC:
            if stale_since is None:
                stale_since = now
                log(f"РЫНОК СТОИТ: котировка не обновлялась "
                    f"{age / 60:.0f} мин. Новые циклы не открываю.")
                for c in cycles:
                    c["note"] = f"прервано: рынок стоял, котировке {age / 60:.0f} мин"
                    pending.append(close_cycle(c, tape, now))
                cycles = []
                tape.clear()
            if (now - stale_since).total_seconds() > STALE_GIVEUP_MIN * 60:
                log(f"Рынок стоит уже {STALE_GIVEUP_MIN} мин — торгов сегодня "
                    f"нет, закрываю сессию.")
                break
        else:
            if stale_since is not None:
                log("Котировки снова обновляются, продолжаю.")
            stale_since = None
        if last_poll is not None:
            gap = (now - last_poll).total_seconds()
            if gap > GAP_LIMIT_SEC and cycles:
                log(f"ПЕРЕРЫВ В НАБЛЮДЕНИИ {gap / 60:.1f} мин "
                    f"(машина спала?). Отбрасываю {len(cycles)} открытых "
                    f"циклов: их данные больше не непрерывны.")
                for c in cycles:
                    c["note"] = f"прервано: перерыв {gap / 60:.1f} мин"
                    pending.append(close_cycle(c, tape, now))
                cycles = []
                tape.clear()
        last_poll = now
        px = num(q, "last")
        if px:
            tape.append((now, px))

        for c in cycles:
            poll_cycle(c, q, spec, now)
        if live and cycles:
            ex.step(cycles[0], client, account_id, QTY, HOLD_MIN, WAIT_MIN, now, log)

        alive = []
        for c in cycles:
            if now >= c["_end"]:
                pending.append(close_cycle(c, tape, now))
            else:
                alive.append(c)
        cycles = alive

        ready = (last_open is None
                 or (now - last_open).total_seconds() >= NEW_CYCLE_MIN * 60)
        move60 = None
        if (FILTER and stale_since is None and mins_now() < stop_opening
                and len(cycles) < max_par and ready and px):
            move60 = move_last_hour(symbol, px)
            if move60 is None or move60 < MOVE_MIN_PCT:
                txt = "нет данных" if move60 is None else f"{move60:.2f}%"
                log(f"фильтр: движение за час {txt} < {MOVE_MIN_PCT}%, заявку не ставлю")
                last_open = now          # следующая проверка через NEW_CYCLE_MIN
                ready = False
        if (stale_since is None and mins_now() < stop_opening
                and len(cycles) < max_par and ready):
            side = pick_side(seq, z_today)
            c = open_cycle(client, symbol, side, spec, mode, seq)
            if c:
                c["move60_pct"] = None if move60 is None else round(move60, 3)
                if live:
                    ex.place_entry(c, client, account_id, QTY, log)
                cycles.append(c)
                seq += 1
                last_open = now
                storona = "продажа" if side < 0 else "покупка"
                extra = f", движение за час {move60:.2f}%" if move60 is not None else ""
                log(f"цикл {c['cycle_id']}: {storona} по {c['limit_price']} "
                    f"(рынок {c['ref_price']}), впереди в очереди "
                    f"{c['queue_ahead']:.0f} контрактов{extra}")

        if pending:
            append_journal(pending)
            log(f"закрыто циклов: {len(pending)}")
            pending = []
        time.sleep(POLL_SEC)

    now = datetime.now()
    if live:
        for c in cycles:
            ex.flatten(c, client, account_id, QTY, now, log)
    append_journal(pending + [close_cycle(c, tape, now) for c in cycles])
    log("сессия закончена")


def cmd_selftest() -> None:
    """Проверка без единой заявки: связь, символ, стакан, где встала бы заявка
    и сколько контрактов стоит впереди неё. Запускается прямо сейчас."""
    spec = SPECS[ASSET]
    client = FinamClient()
    acc = client.session_details()["account_ids"][0]
    print(f"счёт: {acc}   (клиент в режиме только чтения)")
    symbol = front_symbol(ASSET)
    q = client.last_quote(symbol)["quote"]
    bid, ask, last = num(q, "bid"), num(q, "ask"), num(q, "last")
    spread = round((ask - bid) / spec.tick) if bid and ask else None
    print(f"инструмент: {symbol}   bid {bid}  ask {ask}  last {last}   "
          f"спред {spread} тик(а)")

    bids, asks = book_sizes(client, symbol)
    lo = min(bids) if bids else 0.0
    hi = max(asks) if asks else 0.0
    print(f"стакан: {len(bids)} уровней покупки, {len(asks)} продажи, "
          f"диапазон {lo:g}..{hi:g}")
    print()
    print(f"{'сторона':>9} {'уровень':>9} {'от рынка':>10} {'впереди в очереди':>20}")
    print("-" * 53)
    for side, lbl in ((-1, "продажа"), (1, "покупка")):
        lim = round_away(last * (1 - side * OFFSET_PCT / 100), side, spec.tick)
        book = asks if side < 0 else bids
        qa = book.get(round(lim, 4))
        seen = "нет в стакане" if qa is None else f"{qa:,.0f} контрактов"
        print(f"{lbl:>9} {lim:>9g} {abs(lim - last) / spec.tick:>8.0f} т {seen:>20}")
    print()
    print(f"издержки круга (пассивно в обе стороны): "
          f"{spec.cost_pct(last, True, True):.4f}% = "
          f"{spec.cost_rt(last, True, True):.2f} руб")
    print("Заявки не отправлялись.")


def cmd_status() -> None:
    st = read_state()
    print(f"состояние: {json.dumps(st, ensure_ascii=False)}")
    if not JOURNAL.exists():
        print("журнал пуст - теневой прогон ещё не запускался")
        return
    df = pd.read_csv(JOURNAL)
    print(f"циклов в журнале: {len(df)}   дней: {df['day'].nunique()}   "
          f"режимы: {dict(df['mode'].value_counts())}")
    cols = ["cycle_id", "side", "limit_price", "queue_ahead", "touched",
            "max_pen_ticks", "fill_t1_at", "fill_queue_at"]
    print(df.tail(5)[cols].to_string(index=False))


def cmd_report() -> None:
    """Главный вопрос теста: какая доля касаний превращается в налив и при
    какой глубине прохода. Именно этого бэктест знать не мог."""
    if not JOURNAL.exists():
        sys.exit("журнал пуст")
    df = pd.read_csv(JOURNAL)
    broken = df["note"].astype(str).str.startswith("прервано").sum()
    if broken:
        print(f"исключено прерванных циклов: {broken} "
              f"(машина засыпала посреди сессии)")
        df = df[~df["note"].astype(str).str.startswith("прервано")]
    recon = (df["mode"] == "reconstructed").sum()
    if recon:
        print(f"исключено восстановленных по барам циклов: {recon} - в них нет "
              f"очереди, механику исполнения меряем только по живым. "
              f"Полный архив с результатом: команда trades")
        df = df[df["mode"] != "reconstructed"]
    if df.empty:
        sys.exit("живых теневых циклов пока нет")
    spec = SPECS[ASSET]
    px = float(df["ref_price"].iloc[-1])
    cost = spec.cost_pct(px, True, True)

    print(f"циклов {len(df)}   дней {df['day'].nunique()}   "
          f"{df['day'].min()} .. {df['day'].max()}")
    print(f"дошла цена до уровня: {int(df['touched'].sum())} "
          f"({df['touched'].mean() * 100:.0f}%)")
    print(f"медиана очереди впереди нас: {df['queue_ahead'].median():,.0f} контрактов")
    print(f"издержки круга: {cost:.4f}%")
    print()
    print(f"{'критерий налива':>18} {'наливов':>9} {'доля':>7} "
          f"{'валовая':>10} {'чистая':>9}")
    print("-" * 60)
    for k in list(DEPTHS) + ["queue", "cross"]:
        col, ecol = f"fill_{k}_at", f"exit_px_{k}"
        if col not in df.columns:
            continue
        f = df[df[col].notna() & df[ecol].notna()]
        if f.empty:
            print(f"{k:>18} {0:>9} {0:>6}%")
            continue
        # Прибыль позиции = side * (выход - вход): side=+1 покупка зарабатывает
        # на росте, side=-1 продажа на падении. Здесь стоял минус, и знак всей
        # таблицы был перевёрнут.
        gross = f["side"] * (f[ecol] - f["limit_price"]) / f["limit_price"] * 100
        print(f"{k:>18} {len(f):>9} {len(f) / len(df) * 100:>6.0f}% "
              f"{gross.mean():>+9.3f}% {gross.mean() - cost:>+8.3f}%")

    real = df[df["real_fill_px"].notna()]
    print()
    if len(real):
        print(f"РЕАЛЬНЫХ наливов: {len(real)}   средняя глубина прохода при них "
              f"{real['max_pen_ticks'].mean():.1f} тика")
        print("Какой критерий выше совпал с реальностью, тот и надо ставить")
        print("в бэктест вместо допущения «прошли на один тик».")
    else:
        print("Критерий queue - оптимистичная граница: объём в котировке")
        print("дневной и по всем ценам, а не только по нашему уровню.")
        print()
        print("Реальных наливов пока нет - данные теневые. Они отвечают на")
        print("вопрос о механике исполнения, но НЕ переоценивают величину")
        print("эффекта: теневые циклы идут внахлёст и потому зависимы.")


def cmd_fees() -> None:
    """Замер, ради которого живой режим и нужен: комиссия за ПАССИВНОЕ
    исполнение. В истории счёта таких сделок нет ни одной."""
    if not JOURNAL.exists():
        sys.exit("журнал пуст")
    df = pd.read_csv(JOURNAL)
    real = df[df["real_fill_px"].notna()]
    if real.empty:
        print("Реальных сделок ещё не было, комиссию мерять не на чем.")
        print("Пока действует консервативное допущение из src/specs.py:")
        print("скидки мейкеру нет (MAKER_REBATE_CONFIRMED = False).")
        return
    print(f"дней с реальными сделками: {real['day'].nunique()}")
    print("Комиссия списывается с задержкой в день-два, поэтому считать её")
    print("имеет смысл через пару дней после сделок:")
    print("    python scripts/fee_reality.py")


def cmd_trades(argv: list[str]) -> None:
    """Таблица сделок: вход, выход, PnL в процентах и рублях.

        python scripts/ambush_live.py trades              cross, 8 контрактов
        python scripts/ambush_live.py trades t1 1         другой критерий и размер

    ВАЖНО: сделки гипотетические. Заявки в теневом режиме не отправляются,
    поэтому "налив" - это срабатывание выбранного критерия, а не факт.
    Критерий cross взят по умолчанию как самый надёжный: лучшая встречная
    цена перешагнула наш уровень, значит нас налили бы наверняка.
    """
    live_only = "--live-only" in argv
    argv = [a for a in argv if not a.startswith("--")]
    crit = argv[0] if argv else "cross"
    qty = int(argv[1]) if len(argv) > 1 else 8
    valid = list(DEPTHS) + ["queue", "cross"]
    if crit not in valid:
        sys.exit(f"критерий должен быть одним из: {', '.join(valid)}")
    if not JOURNAL.exists():
        sys.exit("журнал пуст")

    spec = SPECS[ASSET]
    d = pd.read_csv(JOURNAL)
    d = d[~d["note"].astype(str).str.startswith("прервано")]
    if live_only:
        d = d[d["mode"] != "reconstructed"]
    col, ecol = f"fill_{crit}_at", f"exit_px_{crit}"
    f = d[d[col].notna() & d[ecol].notna()].copy()
    # в журнале строки лежат по времени ЗАКРЫТИЯ цикла, а читать
    # таблицу удобно по времени входа в позицию
    f = f.sort_values(col)
    if f.empty:
        sys.exit(f"по критерию {crit} наливов нет")

    f["вход"] = f["limit_price"]
    f["выход"] = f[ecol]
    f["pnl_pct"] = f["side"] * (f["выход"] - f["вход"]) / f["вход"] * 100
    f["cost_rub"] = f["вход"].apply(lambda p: spec.cost_rt(p, True, True)) * qty
    f["gross_rub"] = f["side"] * (f["выход"] - f["вход"]) * spec.point_value * qty
    f["pnl_rub"] = f["gross_rub"] - f["cost_rub"]
    f["чистый_pct"] = f["pnl_rub"] / (f["вход"] * spec.point_value * qty) * 100

    print(f"ЗАСАДА, критерий налива «{crit}», {qty} контракт(ов) на сделку")
    print(f"издержки круга {spec.cost_rt(float(f['вход'].mean()), True, True) * qty:.2f} руб "
          f"на сделку (полностью пассивное исполнение)")
    print("Сделки ГИПОТЕТИЧЕСКИЕ: в теневом режиме заявки не отправляются.")
    nrec = int((f["mode"] == "reconstructed").sum())
    print(f"{VARIANT}. Живых сделок {len(f) - nrec}, восстановленных по барам {nrec} "
          f"(отмечены *). Только живые: флаг --live-only.")
    print()

    print(f"{'дата':>10} {'налив':>8} {'сторона':>8} {'вход':>8} {'выход':>8} "
          f"{'вал.%':>8} {'PnL, %':>8} {'PnL, ₽':>9}")
    print("-" * 76)
    for _, r in f.iterrows():
        t = str(r[col])[11:16]
        print(f"{r['day']:>10} {t:>8} {'ШОРТ' if r['side'] < 0 else 'ЛОНГ':>8} "
              f"{r['вход']:>8.1f} {r['выход']:>8.1f} {r['pnl_pct']:>+7.3f}% "
              f"{r['чистый_pct']:>+7.3f}% {r['pnl_rub']:>+8.0f}" + (" *" if r["mode"] == "reconstructed" else ""))

    tot, gross = f["pnl_rub"].sum(), f["gross_rub"].sum()
    base = (f["вход"] * spec.point_value * qty).sum()
    print("-" * 76)
    print(f"{'ИТОГО':>10} {len(f):>8} {'сделок':>8} "
          f"{'':>8} {'':>8} {gross / base * 100:>+7.3f}% "
          f"{tot / base * 100:>+7.3f}% {tot:>+8.0f}")
    print(f"\nваловая {gross:+,.0f} ₽, издержки {-f['cost_rub'].sum():+,.0f} ₽, "
          f"чистая {tot:+,.0f} ₽")
    print(f"прибыльных {(f['pnl_rub'] > 0).mean() * 100:.0f}%, "
          f"лучшая {f['pnl_rub'].max():+,.0f} ₽, худшая {f['pnl_rub'].min():+,.0f} ₽")
    sd = f["pnl_rub"].std(ddof=1)
    t = f["pnl_rub"].mean() / (sd / np.sqrt(len(f)))
    print(f"средняя {f['pnl_rub'].mean():+,.1f} ₽ при ст.откл {sd:,.0f} ₽  →  t = {t:+.2f}"
          f"{'  (значимо)' if abs(t) > 2 else '  — неотличимо от нуля'}")


COMMANDS = {"session": lambda: cmd_session(sys.argv[2:]), "status": cmd_status,
            "report": cmd_report, "fees": cmd_fees, "selftest": cmd_selftest,
            "trades": lambda: cmd_trades(sys.argv[2:])}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in COMMANDS:
        sys.exit(f"команды: {', '.join(COMMANDS)}")
    COMMANDS[cmd]()
