import unittest
import pandas as pd
from tests import test_research_lab_forward as fixtures
from src.research_lab_v3 import MODELS,replay_v3
from src.research_lab_forward import advance
class V3ForwardTests(unittest.TestCase):
    def test_liquid_signal_matches_offline(self):
        f=fixtures.ForwardLabTests();f.setUp();m=next(m for m in MODELS if m.key=='cocoa_liquid')
        t,_=replay_v3(f.b,'COCOA');r=t[(t.key==m.key)&(t.date==str(f.now.tz_convert('Europe/Moscow').date()))].iloc[0]
        s={};events=advance(s,m,f.b,f.q,f.now,'2025-01-01T00:00:00Z',f.meta)
        self.assertEqual(len(events),1);self.assertEqual(events[0]['side'],r.side)
        self.assertEqual(advance(s,m,f.b,f.q,f.now,'2025-01-01T00:00:00Z',f.meta),[])
    def test_v3_no_backfill_as_forward(self):
        f=fixtures.ForwardLabTests();f.setUp();m=next(m for m in MODELS if m.key=='cocoa_loweff')
        s={};self.assertEqual(advance(s,m,f.b,f.q,f.now,f.now.isoformat(),f.meta),[])
        self.assertEqual(s['status'],'started_after_signal')
if __name__=='__main__':unittest.main()
