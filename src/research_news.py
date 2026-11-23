"""PIT capture of a narrowly scoped scheduled-USDA calendar.

The receipt timestamp is the earliest knowledge claimed by this observer.
This feed makes no claim to cover weather, Brazil, or unscheduled headlines.
"""
from datetime import datetime,timezone,timedelta
from zoneinfo import ZoneInfo
import hashlib
import requests

URL='https://www.nass.usda.gov/data-and-statistics/calendar/release-calendar.ics'
SCOPE='N0_USDA_scheduled_only_v1'
TITLES={'Crop Production','Crop Production Annual Summary','Citrus Fruits'}

def parse_calendar(raw,known_at):
    known=datetime.fromisoformat(known_at);year=known.astimezone(ZoneInfo('America/New_York')).year
    if 'BEGIN:VCALENDAR' not in raw:raise ValueError('Not an iCalendar response')
    # Unfold RFC5545 continuation lines; only the observed UTC DTSTART format is accepted.
    raw=raw.replace('\r\n ','').replace('\n ','');events=[];alltimes=[]
    for block in raw.split('BEGIN:VEVENT')[1:]:
        data={}
        for line in block.split('END:VEVENT',1)[0].splitlines():
            if ':' in line:
                k,v=line.split(':',1);data[k.strip()]=v.strip()
        value=data.get('DTSTART','')
        if not value.endswith('Z'):raise ValueError('Unsupported or ambiguous DTSTART timezone')
        t=datetime.strptime(value,'%Y%m%dT%H%M%SZ').replace(tzinfo=timezone.utc)
        if t.astimezone(ZoneInfo('America/New_York')).year!=year:continue
        alltimes.append(t)
        if data.get('SUMMARY') in TITLES:events.append(dict(time=t.isoformat(),known_at=known_at,title=data['SUMMARY'],uid=data.get('UID')))
    if len(alltimes)<100 or not events or min(alltimes).month!=1 or max(alltimes).month!=12:raise ValueError('Incomplete annual schedule')
    return dict(scope=SCOPE,known_at=known_at,for_day=str(known.astimezone(ZoneInfo('Europe/Moscow')).date()),year=year,events=events,source=URL,source_sha256=hashlib.sha256(raw.encode()).hexdigest(),all_calendar_events=len(alltimes))

def fetch_calendar():
    r=requests.get(URL,timeout=15);r.raise_for_status()
    return parse_calendar(r.text,datetime.now(timezone.utc).isoformat())

def permits_entry(calendar,now):
    if not calendar or calendar.get('scope')!=SCOPE:return False,'USDA_calendar_unavailable'
    if isinstance(now,str):now=datetime.fromisoformat(now)
    known=datetime.fromisoformat(calendar['known_at']);age=(now-known).total_seconds()
    if not 0<=age<=36*3600 or now.astimezone(ZoneInfo('America/New_York')).year!=calendar['year']:return False,'USDA_calendar_stale_or_not_yet_known'
    for e in calendar['events']:
        if datetime.fromisoformat(e['known_at'])>now:continue
        if abs((datetime.fromisoformat(e['time'])-now).total_seconds())<=3600:return False,'USDA_entry_blackout_60min'
    return True,'USDA_schedule_clear'
