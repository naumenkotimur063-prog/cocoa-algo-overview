"""СТРАТЕГИЯ «РАССВЕТ». БОЕВОЙ КОНТУР

enter/exit/recover/watch — тень, без заявок. Команда live — реальные заявки
через src/live_exec.py при явно выданных разрешениях.

Отличие от scripts/dawn_paper.py принципиальное. Бот восстанавливает решение задним
числом по историческим барам - это годится для накопления статистики, но ничего
не говорит о том, сработает ли всё вживую. Здесь же:

  - цена берётся у брокера в момент 11:00, а не из архива после факта,
  - фронтальный контракт определяется на лету,
  - формируется ТОЧНОЕ тело заявки, которое потом реально уйдёт на биржу,
  - замеряются задержки и расхождение котировок Финама с данными Мосбиржи.

Так проверяется всё, кроме самой отправки: доступность данных в нужную минуту,
корректность символов, живой спред, работа авторизации в боевое время.

    python scripts/dawn_live.py enter    запускать в 11:00 МСК
    python scripts/dawn_live.py exit     запускать в 23:45 МСК
    python scripts/dawn_live.py status   текущее состояние
    python scripts/dawn_live.py recover  восстановить сигнал за пропущенный день
                                    (без замеров спреда и задержки - момент упущен)

Размер позиции: 1 контракт какао, 2 контракта кофе. Номиналы при этом почти
равны (5 127 и 5 118 руб), то есть экспозиция по инструментам сбалансирована.

В теневых командах клиент создаётся с allow_trading=False. Команда live
использует отдельный журнал и подтверждённые исполнения через Broker.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import iss, strategy  # noqa: E402
from src.finam import FinamClient, FinamError  # noqa: E402
from src.specs import SPECS  # noqa: E402
from src.storage import append_csv, atomic_json, atomic_text, FileLock  # noqa: E402

CONTRACTS = {"COCOA": 1, "COFFEE": 2}

# Вход привязан к 11:00 МСК. Если запуск случился заметно позже (компьютер
# спал, планировщик догоняет пропуск), СИГНАЛ восстановить можно: он считается
# по барам 07:00-11:00 и больше не меняется. А котировку, спред и задержку
# в момент 11:00 восстановить НЕЛЬЗЯ - момент прошёл. Записать вместо них
# сегодняшние значения означало бы выдать замер 12:20 за замер 11:00.
ENTRY_MIN = 11 * 60   # уточняется по варианту ниже
ENTRY_GRACE_MIN = 10

# Вариант РАССВЕТА выбирается флагом (--eve, --early, --iceexit, --hybrid),
# см. src/dawn_variants.py. Флаг переключает сигнал, время сигнала,
# инструменты, выход и ВСЕ файлы. Без флага - основной РАССВЕТ.
from src import dawn_variants  # noqa: E402
V = dawn_variants.current()
MODE = V["mode"]
STRATEGY_NAME = V["name"]
_sfx = V["sfx"]
STATE = ROOT / "data" / f"dawn{_sfx}_state.json"
JOURNAL = ROOT / "data" / f"dawn{_sfx}_journal.csv"
STOP_HINT = ROOT / "data" / "STOP"   # аварийный файл: закрыться досрочно
LOG = ROOT / "data" / f"dawn{_sfx}.log"
START_MARK = ROOT / "data" / "forward_test_start.txt"
ENTRY_MIN = V["cut"]    # вход в минуту сигнала: 11:00, у РАССВЕТА РАНО 10:30

COLUMNS = ["date", "asset", "symbol", "qty", "side", "z", "drift_pct",
           "price_open", "price_entry", "price_exit", "bid", "ask", "spread_ticks",
           "gross_rub", "cost_rub", "pnl_rub", "latency_ms", "iss_vs_finam",
           "spread_exit_ticks", "order_payload", "status", "logged_at",
           "exit_at", "basis_norm", "basis_exit", "rules_version"]


def log(msg: str) -> None:
    tag = f"[{V['name']}] " if V["flag"] else ""
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {tag}{msg}"
    print(line)
    # Обёртка run_dawn.cmd перенаправляет вывод в тот же dawn.log и держит файл
    # открытым. В Windows это блокирует повторное открытие, поэтому при запуске
    # через планировщик запись отсюда невозможна - и не нужна, вывод уже
    # захвачен перенаправлением. При прямом запуске из консоли она сработает.
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except (PermissionError, OSError):
        pass


def read_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def write_state(s: dict) -> None:
    atomic_json(STATE, s)


def append_journal(row: dict) -> None:
    row.setdefault("rules_version", strategy.RULES_VERSION)
    append_csv(JOURNAL, [row], COLUMNS, ["date", "asset"], ["date", "asset"])


def front_symbol(asset: str) -> tuple[str, str]:
    """Фронтальный контракт на сегодня: (код Мосбиржи, символ Финама)."""
    live = iss.live_contracts(asset)["SECID"].tolist()
    today = date.today()
    best, best_vol = None, -1
    for secid in live:
        bars = iss.candles(secid, str(today - timedelta(days=3)), str(today), iss.D1)
        prior = bars[bars["begin"].dt.date < today] if not bars.empty else bars
        vol = float(prior["volume"].sum()) if not prior.empty else 0.0
        if vol > best_vol:
            best, best_vol = secid, vol
    if best is None or best_vol <= 0:
        raise RuntimeError(f"{asset}: не удалось определить фронтальный контракт")
    return best, f"{best}@RTSX"


def quote(client: FinamClient, symbol: str) -> tuple[dict, float]:
    t0 = time.perf_counter()
    q = client.last_quote(symbol)["quote"]
    return q, (time.perf_counter() - t0) * 1000


def num(q: dict, field: str) -> float | None:
    v = q.get(field)
    return float(v["value"]) if isinstance(v, dict) and v.get("value") else None


def build_order(symbol: str, side: int, qty: int) -> dict:
    """Точное тело заявки для POST /v1/accounts/{id}/orders.

    Формируем, но НЕ отправляем. Записывается в журнал, чтобы к моменту
    включения торговли было видно, что именно уйдёт на биржу.
    """
    return {
        "symbol": symbol,
        "quantity": {"value": str(qty)},
        "side": "SIDE_BUY" if side > 0 else "SIDE_SELL",
        "type": "ORDER_TYPE_MARKET",
        "time_in_force": "TIME_IN_FORCE_DAY",
    }


def cmd_enter() -> None:
    today = str(date.today())
    state = read_state()
    if state.get("date") == today:
        log(f"Вход за {today} уже выполнялся, повтор не требуется.")
        return

    late_by = datetime.now().hour * 60 + datetime.now().minute - ENTRY_MIN
    late = late_by > ENTRY_GRACE_MIN
    if late:
        log(f"Запуск опоздал на {late_by} мин. Сигнал восстановим по барам, "
            f"но котировка, спред и задержка НЕ записываются: они относятся "
            f"к 11:00, а сейчас другое время.")

    client = None if late else FinamClient()   # allow_trading=False
    positions = {}
    computed = 0                    # сколько инструментов реально посчиталось

    for asset in V["assets"]:
        spec, qty = SPECS[asset], CONTRACTS[asset]
        # 23.09.2026: один ReadTimeout в 11:00:55 - и строки за день не
        # появилось вовсе, основной вариант пропустил сделку на +2.8%.
        # Сигнал и котировка берутся с тремя попытками; если котировки нет,
        # вход всё равно записывается по цене из баров, без замеров спреда.
        sig = secid = symbol = None
        q, latency = {}, None
        for attempt in range(3):
            try:
                secid, symbol = front_symbol(asset)
                sig = strategy.compute(asset, mode=MODE, cut_min=V["cut"])
                if not late:
                    q, latency = quote(client, symbol)
                break
            except RuntimeError as e:
                # Сетевой отказ иногда приходит завёрнутым в RuntimeError
                # (01.10.2026: просроченный токен прилетел так, и повтора
                # не случилось). Такие ошибки повторяем, остальные - нет.
                if any(k in str(e) for k in ("JWT", "401", "ReadTimeout", "сеть")):
                    log(f"{asset}: связь — {str(e)[:70]}, попытка {attempt + 1} из 3")
                    sig = None
                    time.sleep(5)
                    continue
                log(f"{asset}: сигнал не посчитан — {e}")
                sig = None
                break
            except FinamError as e:
                log(f"{asset}: связь с Финамом — {str(e)[:70]}, "
                    f"попытка {attempt + 1} из 3")
                time.sleep(5)
        if sig is None:
            continue
        if not late and not q:
            log(f"{asset}: котировка так и не пришла, пишу вход по цене бара "
                f"{sig.price_11} без замеров спреда")

        last = num(q, "last")
        bid, ask = num(q, "bid"), num(q, "ask")
        spread = round((ask - bid) / spec.tick, 1) if bid and ask else None
        diff = round(last - sig.price_11, 4) if last else None

        log(f"{asset} {symbol}: дрейф {sig.drift_pct:+.2f}%, z={sig.z:+.2f}, "
            f"решение {'ЛОНГ' if sig.side > 0 else 'ШОРТ' if sig.side < 0 else 'вне рынка'}")
        if late:
            log("  замеры исполнения пропущены: запуск не в 11:00")
        else:
            log(f"  Финам: last={last} bid={bid} ask={ask} спред={spread} тика, "
                f"задержка {latency:.0f} мс")
        log(f"  ISS цена на 11:00 = {sig.price_11}, расхождение с Финамом {diff}")

        order = build_order(symbol, sig.side, qty) if sig.side else None
        if order:
            log(f"  ЗАЯВКА (не отправлена): {json.dumps(order, ensure_ascii=False)}")

        row = {
            "date": today, "asset": asset, "symbol": symbol, "qty": qty,
            "side": sig.side, "z": round(sig.z, 3),
            "drift_pct": round(sig.drift_pct, 3),
            "price_open": sig.price_open, "price_entry": last or sig.price_11,
            "price_exit": None, "bid": bid, "ask": ask, "spread_ticks": spread,
            "gross_rub": None, "cost_rub": None, "pnl_rub": None,
            "latency_ms": None if latency is None else round(latency),
            "iss_vs_finam": diff,
            "order_payload": json.dumps(order, ensure_ascii=False) if order else None,
            "status": (("в позиции" if sig.side else "пропуск")
                       + (", восстановлено без замеров" if late else "")),
            "logged_at": datetime.now().isoformat(timespec="seconds"),
        }
        append_journal(row)
        computed += 1
        if sig.side:
            positions[asset] = {"symbol": symbol, "side": sig.side, "qty": qty,
                                "entry": row["price_entry"]}

    # Состояние помечаем выполненным ТОЛЬКО если хоть один инструмент посчитался.
    # Иначе запуск не вовремя (до открытия торгов, в выходной, при сбое ISS)
    # закрыл бы день, и настоящий запуск в 11:00 его молча пропустил.
    if not computed:
        log("Ни один инструмент не посчитан — день НЕ помечен выполненным, "
            "запуск в 11:00 отработает штатно.")
        return

    write_state({"date": today, "positions": positions})
    log(f"Вход зафиксирован. Посчитано инструментов: {computed}, "
        f"позиций открыто: {len(positions)}. Заявки НЕ отправлялись.")



def last_bar_price(symbol: str, d: date) -> float | None:
    """Последняя цена дня по минутным барам - запасной источник для выхода."""
    try:
        from src.marketdata import finam_candles
        b = finam_candles(symbol.split("@")[0], str(d), str(d), 1)
        if b.empty:
            return None
        m = b["begin"].dt.hour * 60 + b["begin"].dt.minute
        b = b[m < 23 * 60 + 45]
        return float(b["close"].iloc[-1]) if not b.empty else None
    except Exception as e:                        # noqa: BLE001
        log(f"минутные бары недоступны: {type(e).__name__}")
        return None


def fill_money(df, i, spec, r) -> None:
    """Посчитать деньги по строке, у которой уже есть цена выхода."""
    entry, px = float(r["price_entry"]), float(df.at[i, "price_exit"])
    qty, side = int(r["qty"]), int(r["side"])
    gross = side * (px - entry) * spec.point_value * qty
    cost = spec.cost_rt(entry) * qty
    df.at[i, "gross_rub"] = round(gross, 2)
    df.at[i, "cost_rub"] = round(cost, 2)
    df.at[i, "pnl_rub"] = round(gross - cost, 2)


def cmd_exit() -> None:
    """Фиксация цены закрытия по ВСЕМ инструментам, а не только по открытым.

    Цена закрытия нужна и в дни без сделок: без неё по боевому журналу нельзя
    посчитать таблицу порогов - при пороге ниже сегодняшнего z сделка бы
    состоялась, и её результат надо уметь восстановить. Раньше выход
    отрабатывал только по открытым позициям, и такие дни оставались пустыми.
    """
    today = str(date.today())
    if not JOURNAL.exists():
        log(f"Боевой журнал пуст — за {today} не было входа.")
        return

    df = pd.read_csv(JOURNAL)
    rows = df[df["date"] == today]
    if rows.empty:
        log(f"Записей за {today} нет — вход в 11:00 не отрабатывал.")
        return
    if rows["price_exit"].notna().all():
        log(f"Выход за {today} уже записан, повтор не требуется.")
        return
    # РАССВЕТ ДО ICE выходит на закрытии ICE: 20:30 летом, 21:30 зимой.
    # Таймеры стоят на оба времени, лишний запуск просто ничего не делает.
    if V["exit"] in ("ice", "converge"):
        now_min = datetime.now().hour * 60 + datetime.now().minute
        close_min = strategy.ice_close_minute(date.today())
        if now_min < close_min:
            log(f"ICE закрывается в {close_min // 60:02d}:{close_min % 60:02d}, "
                f"выходить рано.")
            return

    state = read_state()
    positions = state.get("positions", {}) if state.get("date") == today else {}
    client = FinamClient()          # allow_trading=False

    for i, r in rows.iterrows():
        asset, spec = r["asset"], SPECS[r["asset"]]
        if pd.notna(r["price_exit"]):
            continue                    # уже закрыто при схождении
        # 22.09.2026: один ReadTimeout в 23:45 оставил шорт по какао без цены
        # выхода, строка так и висела "в позиции". Поэтому три попытки, а если
        # связи нет совсем - цена закрытия из минутных баров: выход всё равно
        # должен быть зафиксирован.
        q = None
        for attempt in range(3):
            try:
                q, _ = quote(client, r["symbol"])
                break
            except FinamError as e:
                log(f"{asset}: котировка не пришла ({str(e)[:60]}), попытка {attempt + 1} из 3")
                time.sleep(5)
        if q is None:
            px = last_bar_price(r["symbol"], target)
            if px is None:
                log(f"{asset}: ни котировки, ни баров - выход не зафиксирован, "
                    f"допишет ночной догон")
                continue
            log(f"{asset}: выход записан по минутному бару, {px}")
            df.at[i, "price_exit"] = px
            df.at[i, "status"] = "закрыто, цена выхода по бару (котировка недоступна)"
            fill_money(df, i, spec, r)
            continue

        px = num(q, "last")
        if px is None:
            log(f"{asset}: в котировке нет цены; выход не зафиксирован")
            continue
        df.at[i, "price_exit"] = px

        # Вечерний спред пишем отдельной колонкой. Он нужен, чтобы закрыть
        # вопрос о втором слепом окне (20:30-23:50): статистически эффект там
        # сильнее утреннего (t=-4.14), но при вечернем объёме в 1-2% дневного
        # спред может съесть его целиком. Пока это предположение, а не факт.
        bid_e, ask_e = num(q, "bid"), num(q, "ask")
        if bid_e and ask_e:
            df.at[i, "spread_exit_ticks"] = round((ask_e - bid_e) / spec.tick, 1)

        pos = positions.get(asset)
        if not pos:
            df.at[i, "status"] = "пропуск, цена закрытия записана"
            log(f"{asset} {r['symbol']}: сделки не было, закрытие {px} записано")
            continue

        gross = pos["side"] * (px - pos["entry"]) * spec.point_value * pos["qty"]
        cost = spec.cost_rt(pos["entry"]) * pos["qty"]
        df.at[i, "gross_rub"] = round(gross, 2)
        df.at[i, "cost_rub"] = round(cost, 2)
        df.at[i, "pnl_rub"] = round(gross - cost, 2)
        df.at[i, "status"] = "закрыто"

        order = build_order(r["symbol"], -pos["side"], pos["qty"])
        log(f"{asset} {r['symbol']}: выход {pos['entry']} -> {px}, "
            f"итог {gross - cost:+,.0f} руб")
        log(f"  ЗАЯВКА НА ЗАКРЫТИЕ (не отправлена): "
            f"{json.dumps(order, ensure_ascii=False)}")

    atomic_text(JOURNAL, df.to_csv(index=False))
    unfinished = set(df.loc[(df["date"] == today) & df["price_exit"].isna(), "asset"])
    write_state({"date": today, "positions": {a: p for a, p in positions.items() if a in unfinished}})
    log("Выход зафиксирован. Заявки НЕ отправлялись.")


def cmd_status() -> None:
    print(f"Размер позиции: " +
          ", ".join(f"{a} {n} контр." for a, n in CONTRACTS.items()))
    margin = sum(SPECS[a].margin * n for a, n in CONTRACTS.items())
    print(f"Совокупное ГО: {margin:,.0f} руб\n")

    state = read_state()
    print(f"Состояние: {state.get('date', 'нет записей')}, "
          f"открытых позиций {len(state.get('positions', {}))}")

    if not JOURNAL.exists():
        print("Журнал пуст.")
        return
    df = pd.read_csv(JOURNAL)
    print(f"\nЗаписей в боевом журнале: {len(df)}")
    done = df[df["status"].astype(str).str.startswith("закрыто")]
    if not done.empty:
        pnl = done["pnl_rub"].astype(float)
        print(f"Закрыто сделок: {len(done)}, итог {pnl.sum():+,.0f} руб")
    if "spread_ticks" in df and df["spread_ticks"].notna().any():
        print(f"Медианный спред: {df['spread_ticks'].median():.1f} тика")
    if "latency_ms" in df and df["latency_ms"].notna().any():
        print(f"Медианная задержка API: {df['latency_ms'].median():.0f} мс")
    if "iss_vs_finam" in df and df["iss_vs_finam"].notna().any():
        print(f"Медианное расхождение ISS и Финама: "
              f"{df['iss_vs_finam'].abs().median():.4f}")

    print(f"\nПоследние записи:")
    cols = ["date", "asset", "side", "z", "price_entry", "price_exit", "pnl_rub"]
    print(df[cols].tail(8).to_string(index=False))


def cmd_recover() -> None:
    """Восстановить сигнал за пропущенный день, БЕЗ замеров исполнения.

        python scripts/dawn_live.py recover              за сегодня
        python scripts/dawn_live.py recover 2026-09-08   за конкретный день

    Если запуск в 11:00 не состоялся (компьютер спал, сбой), сигнал восстановим:
    дрейф и z считаются по барам ISS с 07:00 до 11:00, они не меняются.

    А вот котировку, спред и задержку в момент 11:00 восстановить нельзя -
    момент прошёл. Записывать вместо них сегодняшние значения было бы подлогом:
    спред в 12:30 не равен спреду в 11:00, и такая цифра испортила бы всю
    статистику качества исполнения. Поэтому эти поля остаются пустыми.

    Цену закрытия для завершённого дня подставляем: она из тех же баров и
    от момента запуска не зависит.
    """
    arg = sys.argv[2] if len(sys.argv) > 2 else None
    try:
        target = date.fromisoformat(arg) if arg else date.today()
    except ValueError:
        sys.exit(f"Дата должна быть в виде ГГГГ-ММ-ДД, получено: {arg}")
    if START_MARK.exists():
        start = date.fromisoformat(START_MARK.read_text(encoding="utf-8").strip())
        if target < start:
            sys.exit(f"{target} раньше начала форвард-теста ({start}). "
                     f"Этот день уже учтён в бэктесте.")
    recover_day(target)


def recover_day(target: date) -> int:
    """Восстановить один день. Возвращает число записанных инструментов.

    Вынесено из cmd_recover, чтобы вечерний прогон dawn_paper.py catchup
    заполнял пропуски ЭТИМ ЖЕ кодом, а не своим отдельным расчётом: два
    независимых расчёта одного сигнала и дали расхождение 14.09.2026.
    """

    df = pd.read_csv(JOURNAL) if JOURNAL.exists() else pd.DataFrame(columns=COLUMNS)
    # Проверяем по ПАРЕ день+инструмент: 23.09.2026 таймаут Финама оставил день
    # с одной строкой по кофе, и проверка "день уже есть" не дала восстановить
    # пропавшее какао.
    have = ({(str(d), a) for d, a in zip(df["date"], df["asset"])}
            if not df.empty else set())
    if all((str(target), a) in have for a in V["assets"]):
        log(f"Записи за {target} уже есть, восстановление не требуется.")
        return 0

    done = 0
    for asset in V["assets"]:
        if (str(target), asset) in have:
            continue
        spec, qty = SPECS[asset], CONTRACTS[asset]
        try:
            bars = strategy.front_contract_bars(asset)
            sig = strategy.compute(asset, bars=bars, as_of=target, mode=MODE,
                                   cut_min=V["cut"])
        except (RuntimeError, FinamError) as e:
            log(f"{asset}: ОШИБКА — {e}")
            continue

        day_bars = bars[bars["date"].dt.date == target]
        last_min = day_bars["begin"].max() if not day_bars.empty else None
        over = bool(last_min is not None and (
            target < date.today()
            or last_min.hour * 60 + last_min.minute >= 23 * 60 + 45))
        close = float(day_bars["close"].iloc[-1]) if over else None
        conv_note = ""
        if V["exit"] in ("ice", "converge") and not day_bars.empty:
            cm = strategy.ice_close_minute(target)
            bm = day_bars["begin"].dt.hour * 60 + day_bars["begin"].dt.minute
            before_ice = day_bars[bm < cm]
            ice_over = target < date.today() or (
                datetime.now().hour * 60 + datetime.now().minute >= cm)
            close = (float(before_ice["close"].iloc[-1])
                     if ice_over and not before_ice.empty else None)
        if V["exit"] == "converge" and sig.side and close is not None:
            # выход по историческому базису: первая минута после открытия ICE,
            # когда side * (базис - норма) >= 0; иначе остаётся закрытие ICE
            try:
                from src import basis as bs
                cl = FinamClient()
                si = bs.si_symbol(cl)
                nrm = bs.norm(cl, target, sig.symbol, si)
                db = bs.day_basis(cl, target, sig.symbol, si)
                cmn = strategy.ice_close_minute(target)
                if nrm is not None and not db.empty:
                    mm = db["begin"].dt.hour * 60 + db["begin"].dt.minute
                    hit = db[(mm >= 11 * 60) & (mm < cmn)
                             & (sig.side * (db["basis"] - nrm[0]) >= 0)]
                    if not hit.empty:
                        close = float(hit["moex"].iloc[0])
                        conv_note = f", схождение в {hit['begin'].iloc[0]:%H:%M}"
                    else:
                        conv_note = ", схождения не было - закрытие ICE"
                else:
                    conv_note = ", базис не посчитан - закрытие ICE"
            except (FinamError, RuntimeError) as e:
                log(f"{asset}: базис не посчитан ({e}) - выход на закрытии ICE")

        gross = cost = pnl = None
        if sig.side and close is not None:
            gross = sig.side * (close - sig.price_11) * spec.point_value * qty
            cost = spec.cost_rt(sig.price_11) * qty
            pnl = gross - cost

        act = {1: "ЛОНГ", -1: "ШОРТ", 0: "вне рынка"}[sig.side]
        log(f"{asset} {sig.symbol}: дрейф {sig.drift_pct:+.2f}%, "
            f"z={sig.z:+.2f}, {act}")
        log(f"  цена 11:00 = {sig.price_11} (из ISS), закрытие "
            f"{close if close is not None else 'сессия не закончена'}")
        log(f"  спред и задержка НЕ замерены — запуск в 11:00 был пропущен")

        append_journal({
            "date": str(target), "asset": asset, "symbol": sig.symbol,
            "qty": qty, "side": sig.side, "z": round(sig.z, 3),
            "drift_pct": round(sig.drift_pct, 3),
            "price_open": sig.price_open, "price_entry": sig.price_11,
            "price_exit": close, "bid": None, "ask": None, "spread_ticks": None,
            "gross_rub": round(gross, 2) if gross is not None else None,
            "cost_rub": round(cost, 2) if cost is not None else None,
            "pnl_rub": round(pnl, 2) if pnl is not None else None,
            "latency_ms": None, "iss_vs_finam": None, "spread_exit_ticks": None,
            "order_payload": None,
            "status": ("закрыто" if sig.side and close is not None else "пропуск")
                      + conv_note + ", восстановлено без замеров исполнения",
            "logged_at": datetime.now().isoformat(timespec="seconds"),
        })
        done += 1

    if done:
        log(f"Восстановлено инструментов: {done} за {target}. "
            f"Замеры спреда и задержки за этот день потеряны безвозвратно.")
    return done


def cmd_watch() -> None:
    """РАССВЕТ ДО СХОЖДЕНИЯ: следить за базисом с ICE и выйти при схождении.

    Запускается таймером до открытия ICE и работает до её закрытия. Норма -
    базис на закрытии ICE накануне (src/basis.py). Как только
    side * (базис - норма) >= 0, позиция закрывается по котировке Мосбиржи.
    Если схождения не было, позицию закроет обычный exit на закрытии ICE.
    """
    if V["exit"] != "converge":
        sys.exit("watch нужен только варианту --converge")
    from src import basis as bs

    today = date.today()
    state = read_state()
    positions = state.get("positions", {}) if state.get("date") == str(today) else {}
    if not positions:
        log("Открытых позиций нет - следить не за чем.")
        return

    client = FinamClient()
    si = bs.si_symbol(client)
    close_min = strategy.ice_close_minute(today)
    refs = {}
    for asset, pos in positions.items():
        n = bs.norm(client, today, pos["symbol"].split("@")[0], si)
        if n is None:
            log(f"{asset}: норма базиса не посчитана - выход будет на закрытии ICE")
            continue
        refs[asset] = n[0]
        log(f"{asset}: норма базиса {n[0]:+.3f}% (закрытие ICE {n[1]}), курс {si}, "
            f"позиция {'ЛОНГ' if pos['side'] > 0 else 'ШОРТ'} от {pos['entry']}")

    while refs:
        now = datetime.now()
        if now.hour * 60 + now.minute >= close_min:
            log("ICE закрылась, схождения не было - выход на закрытии ICE (команда exit)")
            return
        for asset in list(refs):
            pos = positions[asset]
            try:
                r = bs.basis_now(client, pos["symbol"], si)
            except FinamError as e:
                log(f"{asset}: котировки недоступны - {str(e)[:100]}")
                continue
            if r is None:
                continue                          # ICE ещё не открылась
            b, px = r
            if pos["side"] * (b - refs[asset]) < 0:
                continue
            spec = SPECS[asset]
            df = pd.read_csv(JOURNAL).reindex(columns=COLUMNS)
            # пустые колонки pandas читает как float и не принимает в них строку
            df = df.astype({"exit_at": object, "status": object})
            i = df[(df["date"] == str(today)) & (df["asset"] == asset)].index[0]
            gross = pos["side"] * (px - pos["entry"]) * spec.point_value * pos["qty"]
            cost = spec.cost_rt(pos["entry"]) * pos["qty"]
            for col, val in (("price_exit", px), ("exit_at", now.isoformat(timespec="seconds")),
                             ("basis_norm", round(refs[asset], 4)), ("basis_exit", round(b, 4)),
                             ("gross_rub", round(gross, 2)), ("cost_rub", round(cost, 2)),
                             ("pnl_rub", round(gross - cost, 2)), ("status", "закрыто, схождение")):
                df.loc[i, col] = val
            atomic_text(JOURNAL, df.reindex(columns=COLUMNS).to_csv(index=False))
            positions.pop(asset)
            refs.pop(asset)
            write_state({"date": str(today), "positions": positions})
            order = build_order(pos["symbol"], -pos["side"], pos["qty"])
            log(f"{asset}: СХОЖДЕНИЕ в {now:%H:%M:%S}, базис {b:+.3f}%, выход "
                f"{pos['entry']} -> {px}, итог {gross - cost:+,.0f} руб")
            log(f"  ЗАЯВКА НА ЗАКРЫТИЕ (не отправлена): {json.dumps(order, ensure_ascii=False)}")
        time.sleep(20)


# --------------------------------------------------------------------------
# живой режим: настоящие заявки
# --------------------------------------------------------------------------

def cmd_live() -> None:
    """Confirmed market entry and exit. Shadow commands remain separate."""
    if "--live" not in sys.argv:
        sys.exit("Нужен --live")
    if V["exit"] == "converge":
        sys.exit("Реальное схождение пока не реализовано")
    from src.live_exec import Broker
    from src.live_session import run_market_session, minute_now
    def arg(key, default=None):
        return sys.argv[sys.argv.index(key)+1] if key in sys.argv else default
    asset=arg("--asset", V["assets"][0]).upper()
    if asset not in V["assets"]:
        sys.exit("Инструмент не входит в этот вариант")
    entry_min=V["cut"]
    now_min=minute_now()
    if now_min > entry_min+ENTRY_GRACE_MIN:
        sys.exit("Окно входа пропущено; поздний вход по старому сигналу запрещён")
    exit_min=strategy.ice_close_minute(date.today()) if V["exit"]=="ice" else 23*60+44
    secid,symbol=front_symbol(asset)
    br=Broker(f"dawn{_sfx or '_main'}_{asset.lower()}",log,qty=1,account_id=arg("--account"))
    signal_record={}
    def signal():
        sig=strategy.compute(asset,mode=MODE,cut_min=entry_min,require_finam=True)
        if minute_now() > entry_min + ENTRY_GRACE_MIN:
            raise RuntimeError("Расчёт закончился после окна входа; заявка не отправляется")
        signal_record["signal"]=sig
        return sig.side
    result=run_market_session(br,symbol,SPECS[asset],signal,entry_min,exit_min,once=True)
    if result:
        sig=signal_record["signal"]
        # Real executions use their own journal, never overwrite the shadow experiment.
        from src.storage import append_csv
        row={"date":str(date.today()),"asset":asset,"symbol":symbol,"qty":1,
             "z":sig.z,"drift_pct":sig.drift_pct,"status":"ЖИВАЯ СДЕЛКА",**result}
        columns=list(row)
        append_csv(ROOT/"data"/f"live_dawn{_sfx}_{asset.lower()}_journal.csv",
                   [row],columns,["date","asset"],["date","asset"])
        log(f"Подтверждённая сделка: {result['pnl_rub']:+.2f} руб")


COMMANDS = {"enter": cmd_enter, "exit": cmd_exit, "watch": cmd_watch,
            "live": cmd_live, "status": cmd_status,
            "recover": cmd_recover}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in COMMANDS:
        print(__doc__)
        raise SystemExit(2)
    if cmd in ("enter", "exit", "recover", "watch"):
        with FileLock(JOURNAL.with_suffix(".process.lock")):
            COMMANDS[cmd]()
    else:
        COMMANDS[cmd]()
