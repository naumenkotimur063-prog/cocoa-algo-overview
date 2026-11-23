import unittest
from datetime import datetime,timezone
from pathlib import Path
from src.research_news import parse_calendar,permits_entry,SCOPE
from src.research_forward import advance
from src.research_variants import RULES
from tests.test_research_variants import bars

class NewsTests(unittest.TestCase):
    def calendar(self):
        return dict(scope=SCOPE,known_at='2026-11-09T14:00:00+00:00',year=2026,events=[dict(time='2026-11-10T17:00:00+00:00',known_at='2026-11-09T14:00:00+00:00')])
    def test_cannot_use_calendar_before_received(self):
        self.assertFalse(permits_entry(self.calendar(),datetime(2026,11,9,13,tzinfo=timezone.utc))[0])
    def test_blackout_and_regular_hour(self):
        self.assertTrue(permits_entry(self.calendar(),datetime(2026,11,10,15,tzinfo=timezone.utc))[0])
        self.assertFalse(permits_entry(self.calendar(),datetime(2026,11,10,16,tzinfo=timezone.utc))[0])
        self.assertFalse(permits_entry(self.calendar(),datetime(2026,11,10,18,tzinfo=timezone.utc))[0])
    def test_stale_feed_blocks(self):
        self.assertFalse(permits_entry(self.calendar(),datetime(2026,11,12,15,tzinfo=timezone.utc))[0])
    def test_new_scope_does_not_backfill_earlier_orb(self):
        rule=next(r for r in RULES if r.key=='oj_news_orb');t='2026-11-09T14:30:00+00:00';q=dict(timestamp=t,bid=120,ask=121,last=120)
        e=advance({},rule,bars(start='2026-11-09'),q,{},t,t,self.calendar())
        self.assertFalse(any(x['kind']=='paper_entry' for x in e))
        self.assertTrue(any(x.get('reason')=='range_formed_before_start' for x in e))
    def test_incomplete_calendar_is_rejected(self):
        with self.assertRaises(ValueError):parse_calendar('BEGIN:VCALENDAR\nEND:VCALENDAR','2026-11-09T14:00:00+00:00')
    def test_blackout_cancels_pending_but_does_not_prevent_exit(self):
        rule=next(r for r in RULES if r.key=='oj_news_quiet');t='2026-11-10T16:00:00+00:00';q=dict(timestamp=t,bid=100,ask=101,last=100)
        s=dict(date='2026-11-10',pending=dict(buy=99,sell=102))
        e=advance(s,rule,bars(start='2026-11-10'),q,{},t,'2026-11-09T00:00:00+00:00',self.calendar())
        self.assertIsNone(s['pending']);self.assertTrue(any(x['kind']=='paper_cancel' for x in e))
        s=dict(position=dict(entry=99,side=1,entry_at=t,deadline='2026-11-10T18:00'))
        e=advance(s,rule,bars(start='2026-11-10'),q,{},t,'2026-11-09T00:00:00+00:00',self.calendar())
        self.assertTrue(any(x['kind']=='paper_exit' for x in e))

if __name__=='__main__':unittest.main()
