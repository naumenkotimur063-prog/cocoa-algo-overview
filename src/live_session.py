"""Shared market-entry lifecycle, with confirmed executions and guaranteed cleanup."""
import time
from datetime import datetime
from src.live_exec import LiveBlocked


def minute_now():
    now = datetime.now()
    return now.hour*60+now.minute


def run_market_session(br, symbol, spec, signal, start_min, end_min, *, once=False, poll=20):
    """signal() returns -1/0/+1. No quote can stand in for a broker fill."""
    entry = None
    exits = {}
    result = None
    side = 0
    authorized = False
    try:
        br.assert_flat([symbol])
        authorized = True
        while minute_now() < end_min:
            reason = br.blocked()
            if reason:
                br.log(f'Остановка: {reason}')
                break
            if minute_now() < start_min:
                time.sleep(min(poll, 10))
                continue
            if entry is None:
                side = signal()
                if side:
                    entry = br.enter_market(symbol, side)
                    br.log(f'Вход подтверждён: {entry[0]}')
                elif once:
                    break
            time.sleep(poll)
    finally:
        try:
            if authorized:
                exits = br.flatten([symbol])
            if entry is not None:
                fills = exits.get(symbol, [])
                if len(fills) != 1:
                    raise LiveBlocked('Нет единственного подтверждённого выхода; PnL не записан')
                exit_px, exit_at = fills[0]
                gross = side*(exit_px-entry[0])*spec.point_value*br.qty
                cost = (spec.side_cost(entry[0])+spec.side_cost(exit_px))*br.qty
                br.add_realized(gross-cost)
                result = {'side':side, 'entry_price':entry[0], 'entry_at':entry[1].isoformat(timespec='seconds'),
                    'exit_price':exit_px, 'exit_at':exit_at.isoformat(timespec='seconds'),
                    'gross_rub':round(gross,2), 'cost_rub':round(cost,2), 'pnl_rub':round(gross-cost,2),
                    'pnl_pct':round((gross-cost)/(entry[0]*spec.point_value*br.qty)*100,4)}
        except BaseException:
            br.log('КРИТИЧНО: нулевая позиция НЕ подтверждена. Проверьте счёт в терминале.')
            raise
        finally:
            br.close()
    return result
