import unittest
import pandas as pd
from tests.test_research_lab_v2 import fixture
from src.research_lab_v3 import replay_v3,MODELS
class LabV3Tests(unittest.TestCase):
    def test_prefix_invariance(self):
        b=fixture(28);cut=b.begin.dt.normalize().unique()[24]
        a,_=replay_v3(b,'COCOA');p,_=replay_v3(b[b.begin<cut],'COCOA')
        pd.testing.assert_frame_equal(a[a.date<str(pd.Timestamp(cut).date())].reset_index(drop=True),p.reset_index(drop=True))
    def test_short_exit_and_causality(self):
        b=fixture();t,_=replay_v3(b,'COCOA')
        short=t[t.key=='cocoa_short120']
        self.assertGreater(len(short),0)
        self.assertTrue(short.exit_min.eq(780).all())
        self.assertTrue((t.entry_min>=t.signal_min).all())
    def test_future_volume_cannot_change_filters(self):
        b=fixture();a,_=replay_v3(b,'COCOA')
        b.loc[b.begin.dt.hour>=11,'volume']*=10000
        t,_=replay_v3(b,'COCOA')
        pd.testing.assert_frame_equal(a,t)
    def test_registry(self):
        self.assertEqual(len(MODELS),9);self.assertEqual(len({m.key for m in MODELS}),9)
if __name__=='__main__':unittest.main()
