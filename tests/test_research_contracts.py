import unittest
from datetime import date,datetime,timezone
from src.research_contracts import choose,transition,entry_permitted
from src.research_variants import RULES
from src.research_forward import advance
from tests.test_research_variants import bars

class ContractTests(unittest.TestCase):
    def snapshot(self):
        return dict(known_at='2026-11-09T01:00:00+00:00',securities=[dict(ASSETCODE='COCOA',SECID='CCX6',LASTTRADEDATE='2026-11-23'),dict(ASSETCODE='COCOA',SECID='CCG7',LASTTRADEDATE='2027-02-22')],volumes=[dict(secid='CCX6',day='2026-11-08',volume=100),dict(secid='CCG7',day='2026-11-08',volume=200)])
    def test_current_day_volume_never_selects(self):
        s=self.snapshot();s['volumes'].append(dict(secid='CCX6',day='2026-11-09',volume=1e9))
        self.assertEqual(choose(s,'COCOA',date(2026,11,9)),'CCG7@RTSX')
    def test_held_position_pins_symbol(self):
        symbol,reason=transition(self.snapshot(),'COCOA','CCX6@RTSX',dict(cc_early=dict(position={'entry':100})),RULES,date(2026,11,9),390)
        self.assertEqual(symbol,'CCX6@RTSX');self.assertEqual(reason,'held_contract_pinned')
    def test_pending_order_pins_symbol(self):
        symbol,_=transition(self.snapshot(),'COCOA','CCX6@RTSX',dict(cc_early=dict(pending={'anchor':100})),RULES,date(2026,11,9),390)
        self.assertEqual(symbol,'CCX6@RTSX')
    def test_roll_only_before_session(self):
        self.assertEqual(transition(self.snapshot(),'COCOA','CCX6@RTSX',{},RULES,date(2026,11,9),390)[0],'CCG7@RTSX')
        self.assertEqual(transition(self.snapshot(),'COCOA','CCX6@RTSX',{},RULES,date(2026,11,9),420)[0],'CCX6@RTSX')
    def test_expiry_buffer_and_stale_metadata_block_entry(self):
        s=self.snapshot();now=datetime(2026,11,9,2,tzinfo=timezone.utc)
        self.assertTrue(entry_permitted(s,'COCOA','CCX6@RTSX',now))
        s['securities'][0]['LASTTRADEDATE']='2026-11-11';self.assertFalse(entry_permitted(s,'COCOA','CCX6@RTSX',now))
        s=self.snapshot();s['known_at']='2026-11-07T01:00:00+00:00';self.assertFalse(entry_permitted(s,'COCOA','CCX6@RTSX',now))
    def test_wrong_contract_cannot_close_position(self):
        t='2026-09-01T18:00Z';s=dict(position=dict(side=1,entry=100,entry_at=t,deadline='2026-09-01T11:00',symbol='CCX6@RTSX'))
        q=dict(bid=101,ask=102,last=101,timestamp=t,symbol='CCG7@RTSX')
        e=advance(s,next(r for r in RULES if r.key=='cc_early'),bars(),q,{},t,t)
        self.assertTrue(s['position']);self.assertFalse(any(x['kind']=='paper_exit' for x in e))
    def test_orb_cannot_enter_after_flat_time(self):
        t='2026-09-01T20:45Z';s={};q=dict(bid=120,ask=121,last=120,timestamp=t)
        e=advance(s,next(r for r in RULES if r.key=='oj_orb'),bars(),q,{},t,'2026-08-01T00:00Z')
        self.assertFalse(any(x['kind']=='paper_entry' for x in e));self.assertEqual(e[0]['reason'],'entry_after_flat_deadline')

if __name__=='__main__':unittest.main()
