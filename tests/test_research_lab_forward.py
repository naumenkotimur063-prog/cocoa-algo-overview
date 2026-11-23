import unittest
from unittest.mock import patch
import pandas as pd
from tests.test_research_lab_v2 import fixture
from src.research_lab_v2 import MODELS,replay_v2
from src.research_lab_forward import advance

class ForwardLabTests(unittest.TestCase):
    def setUp(self):
        self.b=fixture();self.model=next(m for m in MODELS if m.key=='cocoa_median')
        self.now=(self.b.begin.max().normalize()+pd.Timedelta(hours=11,minutes=1)).tz_localize('Europe/Moscow').tz_convert('UTC')
        self.q=dict(timestamp=self.now.isoformat(),symbol='X@RTSX',bid=103.9,ask=104.1)
        self.meta=dict(known_at=self.now.isoformat(),securities=[dict(SECID='X',ASSETCODE='COCOA',LASTTRADEDATE='2027-12-31')])
    def runstep(self,s,**kw):
        return advance(s,self.model,self.b,kw.get('q',self.q),kw.get('now',self.now),kw.get('started','2025-01-01T00:00:00Z'),self.meta)
    def test_no_backdated_entry(self):
        s={};self.assertEqual(self.runstep(s,started=self.now.isoformat()),[]);self.assertEqual(s['status'],'started_after_signal')
    def test_stale_quote(self):
        q=dict(self.q,timestamp=(self.now-pd.Timedelta(minutes=2)).isoformat())
        self.assertEqual(self.runstep({},q=q),[])
    def test_offline_signal_and_restart_idempotence(self):
        s={};events=self.runstep(s);self.assertEqual(len(events),1)
        t,_=replay_v2(self.b,'COCOA');row=t[(t.key==self.model.key)&(t.date==str(self.now.tz_convert('Europe/Moscow').date()))].iloc[0]
        self.assertEqual(events[0]['side'],row.side)
        self.assertEqual(events[0]['entry'],self.q['bid'])
        self.assertEqual(self.runstep(s),[])
    def test_exit_and_wrong_contract(self):
        s={};self.runstep(s)
        future=self.now+pd.Timedelta(days=1)
        q=dict(self.q,timestamp=future.isoformat(),symbol='Y@RTSX')
        self.assertEqual(self.runstep(s,now=future,q=q),[])
        q['symbol']='X@RTSX';e=self.runstep(s,now=future,q=q)
        self.assertEqual(e[0]['kind'],'paper_exit');self.assertIsNone(s['position'])
    def test_expiry_blocks_new_entry(self):
        self.meta['securities'][0]['LASTTRADEDATE']=str(self.now.date())
        s={};self.assertEqual(self.runstep(s),[]);self.assertEqual(s['status'],'contract_expiry_or_metadata')
if __name__=='__main__':unittest.main()
