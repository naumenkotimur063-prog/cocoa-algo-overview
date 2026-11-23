"""Шаг 5а: проверка подключения к Finam Trade API. Только чтение, без заявок.

Что делает:
  1. проверяет, что токен на месте,
  2. меняет его на JWT,
  3. показывает доступные счета и права токена,
  4. находит фьючерс на какао в справочнике инструментов,
  5. запрашивает котировку и СТАКАН - это даст настоящий спред вместо оценки,
  6. сверяет цену с данными MOEX ISS.

Формат ответов API заранее неизвестен, поэтому скрипт печатает то, что реально
пришло, а не догадывается о названиях полей. По результатам напишем типизированный
код под фактическую структуру.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import iss  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def show(obj, limit: int = 1400) -> None:
    s = json.dumps(obj, ensure_ascii=False, indent=2)
    print(s[:limit] + (f"\n... (обрезано, всего {len(s)} символов)" if len(s) > limit else ""))


def preflight() -> None:
    env = ROOT / ".env"

    # Блокнот молча дописывает .txt, а Проводник скрывает расширение,
    # поэтому ошибку видно не сразу - ловим её явно
    if not env.exists():
        for wrong in (".env.txt", "env", "env.txt", ".ENV"):
            p = ROOT / wrong
            if p.exists():
                print(f"Найден файл «{wrong}», но нужен именно «.env».\n")
                print("Скорее всего Блокнот дописал расширение. Исправить одной командой:")
                print(f"    cd {ROOT}")
                print(f"    Rename-Item '{wrong}' '.env'\n")
                raise SystemExit(1)

    if not env.exists():
        print("Файл .env не найден.\n")
        print(f"Создай его здесь: {env}")
        print(f"Взяв за образец:  {ROOT / '.env.example'}\n")
        print("Внутри должна быть строка:")
        print("    FINAM_ACCESS_TOKEN=твой_токен_из_личного_кабинета\n")
        print("Токен выпускается на https://tradeapi.finam.ru в разделе «Токены».")
        raise SystemExit(1)


def main() -> None:
    preflight()
    from src.finam import FinamClient, FinamError  # импорт после проверки .env

    hr("1. АВТОРИЗАЦИЯ")
    client = FinamClient()          # только чтение: allow_trading не выставлен
    try:
        jwt = client._jwt()
        print(f"JWT получен, длина {len(jwt)} символов, живёт 15 минут.")
        print("Клиент создан в режиме ТОЛЬКО ЧТЕНИЕ - заявки отправить нельзя.")
    except FinamError as e:
        print(f"ОШИБКА: {e}")
        raise SystemExit(1)

    hr("2. ТОКЕН: КАКИЕ СЧЕТА И ПРАВА")
    details = client.session_details()
    show(details)

    accounts = details.get("account_ids") or []
    if not accounts:
        print("\nВ ответе не видно списка счетов - посмотри структуру выше.")
        return
    account_id = accounts[0]
    print(f"\nБудем работать со счётом: {account_id}")

    hr("3. СОСТОЯНИЕ СЧЁТА")
    try:
        show(client.account(account_id))
    except FinamError as e:
        print(f"не удалось: {e}")

    hr("4. ИЩЕМ ФЬЮЧЕРС НА КАКАО В СПРАВОЧНИКЕ")
    live = iss.live_contracts("COCOA")
    print(f"По данным Мосбиржи сейчас торгуются: {', '.join(live['SECID'])}")

    found = None
    try:
        assets = client.assets()
        items = assets.get("assets", assets if isinstance(assets, list) else [])
        print(f"Инструментов в справочнике Финама: {len(items)}")
        for a in items:
            blob = json.dumps(a, ensure_ascii=False).upper()
            if any(f"\"{s}" in blob or f"{s}@" in blob for s in live["SECID"]):
                found = a
                break
        if found:
            print("\nНайден инструмент:")
            show(found, 600)
        else:
            print("\nПо точному коду не нашлось. Примеры записей справочника:")
            for a in items[:3]:
                show(a, 300)
    except FinamError as e:
        print(f"не удалось получить справочник: {e}")

    # символ для запросов: у Финама он вида CCX6@RTSX, но подтвердим фактом
    symbol = None
    if found:
        symbol = found.get("symbol") or found.get("ticker")
    if not symbol:
        symbol = f"{live['SECID'].iloc[0]}@RTSX"
        print(f"\nСправочник не дал символ, пробуем предположение: {symbol}")

    hr(f"5. КОТИРОВКА И СТАКАН ПО {symbol}")
    for name, fn in (("последняя котировка", lambda: client.last_quote(symbol)),
                     ("стакан", lambda: client.orderbook(symbol))):
        try:
            print(f"\n--- {name} ---")
            show(fn(), 900)
        except FinamError as e:
            print(f"не удалось: {e}")

    hr("6. СВЕРКА С ДАННЫМИ МОСБИРЖИ")
    secid = live["SECID"].iloc[0]
    today = datetime.now(timezone.utc).date()
    m1 = iss.candles(secid, str(today - timedelta(days=5)), str(today), iss.M1)
    if not m1.empty:
        last = m1.iloc[-1]
        print(f"ISS  {secid}: последняя минутка {last['begin']:%Y-%m-%d %H:%M} МСК, "
              f"закрытие {last['close']} руб/кг")
        print("Сравни это значение с котировкой из пункта 5 - они должны совпадать")
        print("с точностью до времени запроса.")

    hr("ИТОГ")
    print("Если пункты 1-3 отработали, подключение живое и можно идти в песочницу.")
    print("Структуры ответов из пунктов 4-5 нужны, чтобы дописать типизированный код.")


if __name__ == "__main__":
    main()
