"""Клиент Finam Trade API.

Схема авторизации двухступенчатая:
  1. секретный токен выпускается вручную в личном кабинете (раздел "Токены"),
  2. он обменивается на JWT через POST /v1/sessions,
  3. JWT живёт 15 минут и кладётся в заголовок Authorization каждого запроса.

Клиент обновляет JWT сам за 2 минуты до истечения, поэтому вызывающему коду
про это думать не нужно.

БЕЗОПАСНОСТЬ: методы, отправляющие заявки, по умолчанию заблокированы и
включаются только явным allow_trading=True. Пока идёт настройка подключения,
случайно отправленная заявка не нужна никому.
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests
from dotenv import load_dotenv

BASE = "https://api.finam.ru"
JWT_TTL = 15 * 60          # столько живёт JWT по документации
JWT_REFRESH_MARGIN = 120   # обновляем заранее, чтобы не попасть на границу


class FinamError(RuntimeError):
    pass


class TradingDisabled(RuntimeError):
    """Попытка отправить заявку клиентом, созданным в режиме только чтения."""


class FinamClient:
    def __init__(self, secret: str | None = None, allow_trading: bool = False) -> None:
        load_dotenv()
        self.secret = secret or os.getenv("FINAM_ACCESS_TOKEN", "").strip()
        if not self.secret:
            raise FinamError(
                "Не найден FINAM_ACCESS_TOKEN. Создай файл .env рядом с проектом "
                "(шаблон в .env.example) и впиши в него токен из личного кабинета."
            )
        self.allow_trading = allow_trading
        self._jwt_value: str | None = None
        self._jwt_issued: float = 0.0
        self._s = requests.Session()

    # ---------- авторизация ----------

    def _jwt(self) -> str:
        if self._jwt_value and time.time() - self._jwt_issued < JWT_TTL - JWT_REFRESH_MARGIN:
            return self._jwt_value

        try:
            r = self._s.post(f"{BASE}/v1/sessions", json={"secret": self.secret}, timeout=30)
        except requests.RequestException as e:
            raise FinamError(f"Авторизация: сеть {type(e).__name__}") from e
        if r.status_code != 200:
            raise FinamError(
                f"Не удалось обменять токен на JWT (HTTP {r.status_code})\n"
                "Проверь, что токен скопирован целиком и не истёк "
                "(у демо-токена срок жизни 2 недели)."
            )
        token = r.json().get("token")
        if not token:
            raise FinamError("В ответе авторизации нет поля token")

        self._jwt_value, self._jwt_issued = token, time.time()
        return token

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        """Документация расходится в том, нужен ли префикс Bearer, поэтому
        пробуем без него, а при 401 повторяем с ним."""
        # Сетевые сбои (таймаут, обрыв соединения) превращаем в FinamError.
        # 15.09.2026 в 13:29 API не ответил за 30 секунд, requests выбросил
        # ReadTimeout, который контуры не ловили: теневая сессия ЗАСАДЫ НА
        # РАССВЕТЕ упала и потеряла 21 открытый цикл. FinamError контуры уже
        # обрабатывают: пропускают опрос и идут дальше.
        # Для отправки заявки таймаут неоднозначен - заявка могла дойти до
        # биржи. Поэтому текст ошибки говорит об этом явно.
        try:
            for attempt in range(2 if method == "GET" else 1):
                r = self._s.request(
                    method, f"{BASE}{path}",
                    headers={"Authorization": self._jwt()}, timeout=30, **kw
                )
                if r.status_code != 401:
                    break
                self._jwt_value = None
        except requests.RequestException as e:
            hint = " (заявка МОГЛА дойти до биржи - проверь список заявок)"                 if method != "GET" else ""
            raise FinamError(f"{method} {path} -> сеть: {type(e).__name__}{hint}") from e
        if not r.ok:
            raise FinamError(f"{method} {path} -> HTTP {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else None

    # ---------- справочная информация ----------

    def session_details(self) -> dict:
        """Информация о токене: какие счета доступны и какие права выданы."""
        try:
            r = self._s.post(f"{BASE}/v1/sessions/details",
                             json={"token": self._jwt()}, timeout=30)
        except requests.RequestException as e:
            raise FinamError(f"sessions/details: сеть {type(e).__name__}") from e
        if not r.ok:
            raise FinamError(f"sessions/details -> HTTP {r.status_code}")
        return r.json()

    def account(self, account_id: str) -> dict:
        return self._request("GET", f"/v1/accounts/{account_id}")

    def assets(self) -> dict:
        return self._request("GET", "/v1/assets")

    def asset(self, symbol: str, account_id: str | None = None) -> dict:
        params = {"account_id": account_id} if account_id else None
        return self._request("GET", f"/v1/assets/{symbol}", params=params)

    # ---------- рыночные данные ----------

    def last_quote(self, symbol: str) -> dict:
        return self._request("GET", f"/v1/instruments/{symbol}/quotes/latest")

    def orderbook(self, symbol: str) -> dict:
        return self._request("GET", f"/v1/instruments/{symbol}/orderbook")

    def bars(self, symbol: str, timeframe: str, start: str, end: str) -> dict:
        return self._request(
            "GET", f"/v1/instruments/{symbol}/bars",
            params={"timeframe": timeframe,
                    "interval.start_time": start, "interval.end_time": end},
        )

    # ---------- заявки (заблокированы по умолчанию) ----------

    def orders(self, account_id: str) -> dict:
        return self._request("GET", f"/v1/accounts/{account_id}/orders")

    def order(self, account_id: str, order_id: str) -> dict:
        return self._request("GET", f"/v1/accounts/{account_id}/orders/{order_id}")

    def place_order(self, account_id: str, order: dict) -> dict:
        if not self.allow_trading:
            raise TradingDisabled(
                "Клиент создан в режиме только чтения. Чтобы отправлять заявки, "
                "явно создай FinamClient(allow_trading=True)."
            )
        return self._request("POST", f"/v1/accounts/{account_id}/orders", json=order)

    def cancel_order(self, account_id: str, order_id: str) -> dict:
        if not self.allow_trading:
            raise TradingDisabled("Клиент создан в режиме только чтения.")
        return self._request("DELETE", f"/v1/accounts/{account_id}/orders/{order_id}")
