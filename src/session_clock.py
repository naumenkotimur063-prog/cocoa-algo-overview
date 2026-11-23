"""Shared leader hours. Missing quotes never imply a market holiday."""
import json
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

MOSCOW = ZoneInfo('Europe/Moscow')
NEW_YORK = ZoneInfo('America/New_York')
# ICE Futures US regular hours, New York local time. Special notices still
# require documented overrides, especially UK/US DST transition weeks.
HOURS = {'COCOA': (285, 810), 'COFFEE': (255, 810), 'ORANGE': (480, 840)}
CLOSED_DAYS = Path(__file__).resolve().parents[1] / 'data' / 'ice_closed_days.json'
OVERRIDES = Path(__file__).resolve().parents[1] / 'config' / 'ice_sessions.json'


class CalendarUnavailable(RuntimeError):
    pass


def leader_window(asset, day):
    overrides = json.loads(OVERRIDES.read_text(encoding='utf8')) if OVERRIDES.exists() else {}
    override = overrides.get(day.isoformat(), {}).get(asset)
    if override:
        start, end = override['open_msk'], override['close_msk']
        if not override.get('source') or not 0 <= start < end < 1440:
            raise CalendarUnavailable('Invalid documented session override')
        return start, end
    noon = datetime.combine(day, time(12), NEW_YORK)
    london = noon.astimezone(ZoneInfo('Europe/London'))
    if day.weekday() < 5 and asset in ('COCOA','COFFEE') and bool(noon.dst()) != bool(london.dst()):
        raise CalendarUnavailable(f'{day}: UK/US transition week requires an ICE notice override for {asset}')
    out = []
    for minute in HOURS[asset]:
        t = datetime.combine(day, time(minute//60, minute%60), NEW_YORK).astimezone(MOSCOW)
        out.append(t.hour*60+t.minute)
    return tuple(out)


def leader_closed(day):
    """Weekends or explicitly reviewed full closures, never stale/missing data."""
    dates = json.loads(CLOSED_DAYS.read_text(encoding='utf8')) if CLOSED_DAYS.exists() else []
    if not isinstance(dates, list):
        raise ValueError('ice_closed_days.json must contain a list of ISO dates')
    return day.weekday() >= 5 or day.isoformat() in dates
