"""СТРАТЕГИЯ «ЗАСАДА». ИСПОЛНЕНИЕ

ЕДИНСТВЕННОЕ МЕСТО В ПРОЕКТЕ, СПОСОБНОЕ ОТПРАВИТЬ ЗАЯВКУ НА БИРЖУ.

Весь код исполнения живого теста второй стратегии собран здесь намеренно:
чтобы проверить, что именно уходит наружу, достаточно прочитать один файл на
сто строк, а не искать вызовы по всему проекту.

Три независимых разрешения, любого из которых достаточно лишить, чтобы
заявки не ушли:

  1. флаг --live в командной строке scripts/ambush_live.py;
  2. переменная окружения AMBUSH_ARMED=yes;
  3. токен в .env с правом торговли - без него FinamClient(allow_trading=True)
     всё равно получит отказ от API.

Ни одно из трёх код себе не выдаёт. Функция check_gates() проверяет второе,
FinamClient.place_order - третье, вызывающий скрипт - первое.

Размер позиции жёстко зафиксирован одним контрактом (QTY в ambush_live.py);
здесь количество приходит параметром и нигде не увеличивается.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone

from src.finam import FinamClient, FinamError


def check_gates() -> None:
    """Второе разрешение. Первое проверяет вызывающий скрипт, третье - API."""
    sys.exit("Старая ЗАСАДА архивная: реальная отправка отключена. Используйте теневой режим.")


def build_order(symbol: str, side: int, qty: int, price: float | None) -> dict:
    """Тело заявки для POST /v1/accounts/{id}/orders.

    price=None означает рыночную заявку - используется только на ВЫХОДЕ,
    чтобы позиция гарантированно закрылась. Вход всегда лимитный: в нём
    весь смысл стратегии.
    """
    o = {"symbol": symbol, "quantity": {"value": str(qty)},
         "side": "SIDE_BUY" if side > 0 else "SIDE_SELL",
         "time_in_force": "TIME_IN_FORCE_DAY"}
    if price is None:
        o["type"] = "ORDER_TYPE_MARKET"
    else:
        o["type"] = "ORDER_TYPE_LIMIT"
        o["limit_price"] = {"value": f"{price:g}"}
    return o


def recent_trades(client: FinamClient, account_id: str, hours: int = 6) -> list[dict]:
    end = datetime.now(timezone.utc)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return client._request(
        "GET", f"/v1/accounts/{account_id}/trades",
        params={"interval.start_time": (end - timedelta(hours=hours)).strftime(fmt),
                "interval.end_time": end.strftime(fmt)})["trades"]


def place_entry(cyc: dict, client: FinamClient, account_id: str, qty: int, log) -> None:
    o = build_order(cyc["symbol"], cyc["side"], qty, cyc["limit_price"])
    r = client.place_order(account_id, o)
    cyc["real_order_id"] = r.get("order_id") or r.get("orderId")
    log(f"ЗАЯВКА ОТПРАВЛЕНА {o} -> id={cyc['real_order_id']}")


def step(cyc: dict, client: FinamClient, account_id: str, qty: int,
         hold_min: int, wait_min: int, now: datetime, log) -> None:
    """Один шаг сопровождения живого цикла: налив -> удержание -> выход.

    Налив ищем в списке СДЕЛОК по order_id. Эта форма ответа проверена на
    реальных данных счёта, в отличие от полей статуса заявки, которые мы
    вживую не видели ни разу.
    """
    oid = cyc.get("real_order_id")

    if oid and cyc["real_fill_at"] is None:
        for t in recent_trades(client, account_id):
            if t.get("order_id") == oid:
                cyc["real_fill_px"] = float(t["price"]["value"])
                cyc["real_fill_at"] = now.isoformat(timespec="seconds")
                waited = (now - datetime.fromisoformat(cyc["opened_at"])).seconds // 60
                log(f"НАЛИЛИ по {cyc['real_fill_px']}, заявка стояла {waited} мин")
                break

    if oid and cyc["real_fill_at"] is None and now > cyc["_deadline"]:
        try:
            client.cancel_order(account_id, oid)
            cyc["note"] = "снята по истечении окна"
            log(f"заявка {oid} снята: не налили за {wait_min} мин")
        except FinamError as e:
            log(f"снять заявку не удалось: {str(e)[:120]}")
        cyc["real_order_id"] = None
        return

    if cyc["real_fill_at"] and cyc["real_exit_at"] is None:
        due = datetime.fromisoformat(cyc["real_fill_at"]) + timedelta(minutes=hold_min)
        if now >= due:
            client.place_order(account_id,
                               build_order(cyc["symbol"], -cyc["side"], qty, None))
            q = client.last_quote(cyc["symbol"])["quote"]
            px = q.get("last", {}).get("value")
            cyc["real_exit_px"] = float(px) if px else None
            cyc["real_exit_at"] = now.isoformat(timespec="seconds")
            log(f"ВЫХОД по рынку около {cyc['real_exit_px']}")


def flatten(cyc: dict, client: FinamClient, account_id: str, qty: int,
            now: datetime, log) -> None:
    """Конец сессии: снять висящую заявку и закрыть позицию. Ночевать нельзя."""
    if cyc.get("real_order_id") and cyc["real_fill_at"] is None:
        try:
            client.cancel_order(account_id, cyc["real_order_id"])
        except FinamError:
            pass
        cyc["real_order_id"] = None
    if cyc["real_fill_at"] and cyc["real_exit_at"] is None:
        client.place_order(account_id,
                           build_order(cyc["symbol"], -cyc["side"], qty, None))
        cyc["real_exit_at"] = now.isoformat(timespec="seconds")
        cyc["note"] = (cyc.get("note", "") + " закрыто в конце сессии").strip()
        log("позиция закрыта по рынку в конце сессии")
