import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.research_lab_v2 import features,replay_v2,MODELS
from src.research_variants import Day

def fixture(days=25):
    frames=[]
    for i,date in enumerate(pd.bdate_range('2026-01-05',periods=days)):
        minute=np.arange(420,1430)
        p=100*(1+(.002+.0004*(i%7))*np.minimum(minute-420,240)/240)
        if i==days-1:p=100*(1+.04*np.minimum(minute-420,240)/240)
        frames.append(pd.DataFrame(dict(begin=date+pd.to_timedelta(minute,unit='m'),secid='X',open=p,close=p,high=p+.01,low=p-.01,volume=10.)))
    return pd.concat(frames,ignore_index=True)

class LabTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(MODELS),15)
        self.assertEqual(len({m.key for m in MODELS}),15)

    def test_features_ignore_future(self):
        b=fixture(1);date=b.begin.iloc[0].normalize()
        before=features(Day(date,b))
        b.loc[b.begin.dt.hour>=11,['open','high','low','close']]*=10
        self.assertEqual(before,features(Day(date,b)))

    @patch('src.research_lab_v2.leader_window',return_value=(720,1200))
    @patch('src.research_lab_v2.leader_closed',return_value=False)
    def test_bar_confirmation_executes_next_minute(self,*_):
        b=fixture(1);mins=b.begin.dt.hour*60+b.begin.dt.minute
        for c in ['open','close']:b[c]=100.
        b['high']=100.01;b['low']=99.99
        b.loc[mins>=750,['open','high','low','close']]+=1
        t,_=replay_v2(b,'COCOA');t=t[t.key.eq('cocoa_closebreak')]
        self.assertEqual(len(t),1)
        self.assertEqual(t.iloc[0].entry_min,751)
        self.assertEqual(t.iloc[0].signal_min,751)

    @patch('src.research_lab_v2.leader_window',return_value=(720,1200))
    @patch('src.research_lab_v2.leader_closed',return_value=False)
    def test_prefix_invariance(self,*_):
        b=fixture(28);cut=b.begin.dt.normalize().unique()[24]
        full,_=replay_v2(b,'COCOA');prefix,_=replay_v2(b[b.begin<cut],'COCOA')
        pd.testing.assert_frame_equal(full[full.date<str(pd.Timestamp(cut).date())].reset_index(drop=True),prefix.reset_index(drop=True))

    @patch('src.research_lab_v2.leader_window',return_value=(720,1200))
    @patch('src.research_lab_v2.leader_closed',return_value=False)
    def test_no_same_day_history_or_future_entry(self,*_):
        b=fixture();t,_=replay_v2(b,'COCOA')
        r=t[(t.key=='cocoa_median')&(t.date==str(b.begin.max().date()))]
        self.assertEqual(len(r),1);self.assertEqual(r.iloc[0].side,-1)
        self.assertTrue((t.entry_min>=t.signal_min).all())

if __name__=='__main__':unittest.main()
