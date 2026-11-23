"""Confirmed execution: unknown broker state stops all new orders.

One live process owns a dedicated account. File locks do not protect against
manual trading or software on another machine. Trading remains opt-in.
"""
from __future__ import annotations
import hashlib
import math
import os
import json
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from src.finam import FinamClient, FinamError
from src.storage import FileLock, atomic_json

DATA = Path(__file__).resolve().parents[1] / 'data'
STOP_FILE = DATA / 'STOP'
MAX_QTY = 1
DAY_LOSS_LIMIT_RUB = 1500.0
CONFIRM_TIMEOUT = 20.0
POLL_CONFIRM = 1.0
TERMINAL = {'ORDER_STATUS_FILLED', 'ORDER_STATUS_CANCELED', 'ORDER_STATUS_CANCELLED',
            'ORDER_STATUS_REJECTED', 'ORDER_STATUS_EXPIRED', 'ORDER_STATUS_EXECUTED',
            'ORDER_STATUS_FAILED', 'ORDER_STATUS_DENIED_BY_BROKER', 'ORDER_STATUS_REJECTED_BY_EXCHANGE'}


class LiveBlocked(RuntimeError):
    pass


def check_gates(strategy):
    if os.getenv('LIVE_ARMED', '').lower() != 'yes':
        raise LiveBlocked('Не выставлено LIVE_ARMED=yes')
    if STOP_FILE.exists():
        raise LiveBlocked('Найден data/STOP')


def build_order(symbol, side, qty, price):
    if side not in (-1, 1) or isinstance(qty, bool) or not isinstance(qty, int) or not 1 <= qty <= MAX_QTY:
        raise LiveBlocked('Недопустимая сторона или количество')
    if not symbol or (price is not None and (not math.isfinite(price) or price <= 0)):
        raise LiveBlocked('Недопустимый инструмент или цена')
    order = dict(symbol=symbol, quantity={'value': str(qty)},
                 side='SIDE_BUY' if side > 0 else 'SIDE_SELL',
                 time_in_force='TIME_IN_FORCE_DAY',
                 type='ORDER_TYPE_MARKET' if price is None else 'ORDER_TYPE_LIMIT')
    if price is not None:
        order['limit_price'] = {'value': f'{price:g}'}
    return order


def pick_account(client, account_id):
    available = client.session_details()['account_ids']
    want = account_id or os.getenv('LIVE_ACCOUNT_ID', '').strip()
    if not want or want not in available:
        raise LiveBlocked('Нужно явно выбрать доступный счёт: --account или LIVE_ACCOUNT_ID')
    return want


def decimal_value(value):
    if not isinstance(value, dict) or 'value' not in value:
        raise LiveBlocked('Отсутствует обязательное Decimal-поле брокера')
    number = float(value['value'])
    if not math.isfinite(number):
        raise LiveBlocked('Неконечное число в ответе брокера')
    return number


class Broker:
    def __init__(self, strategy, log, qty=1, account_id=None):
        check_gates(strategy)
        build_order('validation', 1, qty, None)
        self.strategy, self.log, self.qty = strategy, log, qty
        self.client = FinamClient(allow_trading=True)
        self.account_id = pick_account(self.client, account_id)
        key = hashlib.sha256(self.account_id.encode()).hexdigest()[:20]
        try:
            self._lock = FileLock(DATA / f'account_{key}.lock', blocking=False)
        except OSError as e:
            raise LiveBlocked('На счёте уже работает другой торговый процесс') from e
        self.state_path = DATA / f'live_account_{key}_state.json'
        try:
            self.state = self._read_state()
        except BaseException:
            self.close()
            raise

    def close(self):
        self._lock.close()

    def _read_state(self):
        today = str(datetime.now().date())
        if self.state_path.exists():
            try:
                state = json.loads(self.state_path.read_text(encoding='utf8'))
                if not isinstance(state, dict) or not isinstance(state.get('orders'), dict):
                    raise ValueError('invalid state')
            except (OSError, ValueError) as e:
                raise LiveBlocked('Состояние повреждено; требуется сверка') from e
        else:
            state = {'date': today, 'realized_rub': 0.0, 'orders': {}}
        if state.get('date') != today:
            state.update(date=today, realized_rub=0.0, entries=[])
        return state

    def _save(self):
        try:
            atomic_json(self.state_path, self.state)
        except OSError as e:
            self.state['uncertain'] = 'storage_failure'
            raise LiveBlocked('Состояние не сохранено; новые заявки запрещены') from e

    def _orders(self):
        try:
            response = self.client.orders(self.account_id)
            if not isinstance(response, dict) or not isinstance(response.get('orders', []), list):
                raise ValueError('orders')
            return response.get('orders', [])
        except (FinamError, ValueError, TypeError) as e:
            raise LiveBlocked('Список заявок не подтверждён') from e

    def _active(self, symbols):
        active = []
        for o in self._orders():
            symbol = o.get('order', {}).get('symbol') or o.get('symbol')
            if not symbol and o.get('status') not in TERMINAL:
                raise LiveBlocked('У активной заявки не определён инструмент')
            if symbol in symbols and o.get('status') not in TERMINAL:
                active.append(o)
        return active

    def reconcile(self, symbols):
        self._orders()
        try:
            account = self.client.account(self.account_id)
            if not isinstance(account, dict) or not isinstance(account.get('positions', []), list):
                raise ValueError('positions')
            positions = {}
            for p in account.get('positions', []):
                if p.get('symbol') in symbols:
                    q = decimal_value(p.get('quantity'))
                    if q:
                        if not q.is_integer():
                            raise LiveBlocked('Нецелая фьючерсная позиция')
                        positions[p['symbol']] = q
            return positions
        except (FinamError, ValueError, TypeError) as e:
            raise LiveBlocked('Позиции не подтверждены; счёт не считается пустым') from e

    def assert_flat(self, symbols, flatten=False):
        self.symbols = list(symbols)
        positions, orders = self.reconcile(symbols), self._active(symbols)
        if self.state.get('uncertain'):
            raise LiveBlocked('Неизвестный результат операции: нужна ручная сверка')
        if positions or orders:
            if not flatten:
                raise LiveBlocked('На счёте есть позиция или заявки; запуск отменён')
            self.flatten(symbols)

    def _guard(self):
        check_gates(self.strategy)
        if self.state.get('uncertain'):
            raise LiveBlocked('Неопределённый результат предыдущей операции')
        if self.state.get('realized_rub', 0) <= -DAY_LOSS_LIMIT_RUB:
            raise LiveBlocked('Достигнут дневной предел реализованного убытка')

    def blocked(self):
        try:
            self._guard()
        except LiveBlocked as e:
            return str(e)
        return None

    def _submit(self, symbol, side, price, *, closing=False):
        if not closing:
            self._guard()
        if self.state.get('uncertain'):
            raise LiveBlocked('Неизвестный результат: повторная отправка запрещена')
        order = build_order(symbol, side, self.qty, price)
        cid = uuid.uuid4().hex[:20]
        order.update(client_order_id=cid, comment=self.strategy[:128])
        intent = {'order': order, 'status': 'pending', 'at': datetime.now().isoformat()}
        self.state['orders'][cid] = intent
        self.state['uncertain'] = cid
        self._save()  # durable intent before POST; no blind retry after a timeout or crash
        try:
            response = self.client.place_order(self.account_id, order)
            oid = response.get('order_id') or response.get('orderId')
            if not oid:
                raise LiveBlocked('В ответе нет order_id')
        except (FinamError, LiveBlocked, AttributeError) as e:
            raise LiveBlocked(f'Результат отправки неизвестен, client_order_id={cid}; повтора нет') from e
        intent.update(order_id=str(oid), status='accepted')
        self.state.pop('uncertain', None)
        self._save()
        return str(oid)

    def limit(self, symbol, side, price, *, closing=False):
        return self._submit(symbol, side, price, closing=closing)

    def market(self, symbol, side):
        return self._submit(symbol, side, None)

    def cancel(self, order_id):
        if not order_id:
            return
        try:
            self.client.cancel_order(self.account_id, order_id)
        except FinamError as e:
            try:
                status = self.client.order(self.account_id, order_id).get('status')
            except FinamError:
                status = None
            if status not in TERMINAL:
                raise LiveBlocked(f'Отмена {order_id} не подтверждена') from e
        deadline = time.monotonic() + CONFIRM_TIMEOUT
        while True:
            try:
                status = self.client.order(self.account_id, order_id).get('status')
            except FinamError as e:
                raise LiveBlocked('Терминальное состояние отменяемой заявки неизвестно') from e
            active = [o for o in self._orders() if str(o.get('order_id')) == str(order_id) and o.get('status') not in TERMINAL]
            if not active and status in TERMINAL:
                break
            if time.monotonic() >= deadline:
                raise LiveBlocked('Заявка остаётся активной после отмены')
            time.sleep(POLL_CONFIRM)
        for record in self.state['orders'].values():
            if record.get('order_id') == str(order_id):
                record['status'] = 'terminal'
        self._save()

    def cancel_all(self, symbols):
        for order in self._active(symbols):
            oid = order.get('order_id')
            if not oid:
                raise LiveBlocked('У активной заявки нет идентификатора')
            self.cancel(oid)
        if self._active(symbols):
            raise LiveBlocked('Не все заявки сняты')

    def trades(self, hours=24):
        end = datetime.now(timezone.utc)
        fmt = '%Y-%m-%dT%H:%M:%SZ'
        try:
            response = self.client._request('GET', f'/v1/accounts/{self.account_id}/trades',
                params={'interval.start_time': (end-timedelta(hours=hours)).strftime(fmt),
                        'interval.end_time': end.strftime(fmt)})
            if not isinstance(response, dict) or not isinstance(response.get('trades', []), list):
                raise ValueError('trades')
            return response.get('trades', [])
        except (FinamError, ValueError) as e:
            raise LiveBlocked('Список сделок не подтверждён') from e

    def fill_of(self, order_id):
        if not order_id:
            return None
        unique = {}
        for trade in self.trades():
            if str(trade.get('order_id')) == str(order_id):
                if not trade.get('trade_id'):
                    raise LiveBlocked('У исполнения отсутствует trade_id')
                unique[trade['trade_id']] = trade
        if not unique:
            return None
        total = sum(decimal_value(t.get('size')) for t in unique.values())
        if not math.isclose(total, self.qty):
            raise LiveBlocked(f'Неполное или избыточное исполнение: {total} вместо {self.qty}')
        price = sum(decimal_value(t['price'])*decimal_value(t['size']) for t in unique.values())/total
        try:
            when = max(datetime.fromisoformat(t['timestamp'].replace('Z','+00:00')) for t in unique.values())
            when = when.astimezone(ZoneInfo('Europe/Moscow')).replace(tzinfo=None)
        except (KeyError, ValueError) as e:
            raise LiveBlocked('У исполнения нет корректного времени') from e
        return price, when

    def wait_fill(self, order_id):
        deadline = time.monotonic()+CONFIRM_TIMEOUT
        while True:
            fill = self.fill_of(order_id)
            if fill:
                return fill
            if time.monotonic() >= deadline:
                raise LiveBlocked('Исполнение не подтверждено; котировка не заменяет сделку')
            time.sleep(POLL_CONFIRM)

    def enter_market(self, symbol, side):
        self._guard()
        self.assert_flat([symbol])
        entry_key = self.strategy + ':' + symbol
        if entry_key in self.state.get('entries', []):
            raise LiveBlocked('Вход этой стратегии за день уже выполнялся')
        self.state.setdefault('entries', []).append(entry_key)
        self._save()
        fill = self.wait_fill(self._submit(symbol, side, None))
        if self.reconcile([symbol]).get(symbol) != side*self.qty:
            raise LiveBlocked('Позиция после входа не совпала с исполнением')
        return fill

    def add_realized(self, rub):
        if not math.isfinite(rub):
            raise LiveBlocked('Некорректный PnL')
        self.state['realized_rub'] = round(self.state.get('realized_rub', 0)+rub, 2)
        self._save()

    def flatten(self, symbols):
        if self.state.get('uncertain'):
            raise LiveBlocked('Автозакрытие остановлено: неизвестная заявка; проверьте биржу')
        self.cancel_all(symbols)
        exits = {}
        initial = self.reconcile(symbols)
        for symbol, quantity in initial.items():
            side = -1 if quantity > 0 else 1
            for _ in range(int(abs(quantity))):
                before = self.reconcile([symbol]).get(symbol, 0)
                if not before:
                    break
                if before*quantity <= 0:
                    raise LiveBlocked('Сторона позиции изменилась во время закрытия')
                fill = self.wait_fill(self._submit(symbol, side, None, closing=True))
                deadline = time.monotonic()+CONFIRM_TIMEOUT
                expected = before+side*self.qty
                while self.reconcile([symbol]).get(symbol, 0) != expected:
                    if time.monotonic() >= deadline:
                        raise LiveBlocked('Позиция не обновилась; повтор закрытия запрещён')
                    time.sleep(POLL_CONFIRM)
                exits.setdefault(symbol, []).append(fill)
        if self.reconcile(symbols) or self._active(symbols):
            raise LiveBlocked('Пустая позиция после закрытия не подтверждена')
        return exits
