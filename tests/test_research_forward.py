import unittest
import pandas as pd
from src.research_forward import advance
from src.research_variants import RULES
from tests.test_research_variants import bars

class ForwardTests(unittest.TestCase):
    def rule(self,key):return next(r for r in RULES if r.key==key)
    def q(self,t,bid=99.99,ask=100.01,last=100):return dict(timestamp=t,bid=bid,ask=ask,last=last)

    def test_never_backfills_missed_dawn(self):
        t='2026-09-01T09:00:00Z';s={};e=advance(s,self.rule('cf_hybrid'),bars(),self.q(t),{},t,t)
        self.assertFalse(any(x['kind']=='paper_entry' for x in e))
        self.assertTrue(s['done'])

    def test_quiet_post_is_not_a_fill(self):
        t='2026-09-01T06:00:00Z';s={};e=advance(s,self.rule('oj_quiet'),bars(),self.q(t),{},t,t)
        self.assertEqual([x['kind'] for x in e],['paper_pair'])
        self.assertFalse(s.get('position'))
        later='2026-09-01T06:00:30Z';e=advance(s,self.rule('oj_quiet'),bars(),self.q(later,bid=98.49,ask=98.49+.001),{},later,t)
        self.assertTrue(any(x['kind']=='paper_entry' for x in e))
        self.assertEqual(s['position']['side'],1)

    def test_stale_quote_cannot_close_paper_position(self):
        s=dict(position=dict(side=1,entry=100,entry_at='2026-09-01T05:00Z',deadline='2026-09-01T09:00'))
        e=advance(s,self.rule('oj_quiet'),bars(),self.q('2026-09-01T05:00Z'),{},'2026-09-01T08:00Z','2026-09-01T05:00Z')
        self.assertTrue(s['position']);self.assertFalse(any(x['kind']=='paper_exit' for x in e))

    def test_event_filter_unknown_blocks(self):
        t='2026-09-01T06:00Z';s={};e=advance(s,self.rule('oj_news_quiet'),bars(),self.q(t),{},t,t)
        self.assertEqual(e[0]['reason'],'PIT_event_calendar_not_covered')

    def test_empty_mid_history_is_explicit_skip(self):
        t='2026-09-01T06:00Z';s={};b=pd.DataFrame(columns=['begin','secid'])
        e=advance(s,self.rule('cf_hybrid_mid'),b,self.q(t),{},t,t)
        self.assertEqual(e[0]['reason'],'mid_history_warmup_not_available')

    def test_restart_does_not_repost_same_slot(self):
        t='2026-09-01T06:00Z';s={};advance(s,self.rule('oj_quiet'),bars(),self.q(t),{},t,t)
        e=advance(s,self.rule('oj_quiet'),bars(),self.q(t),{},t,t)
        self.assertFalse(any(x['kind']=='paper_pair' for x in e))

if __name__=='__main__':unittest.main()
