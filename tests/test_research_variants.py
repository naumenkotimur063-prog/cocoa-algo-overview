import unittest
from datetime import date
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.research_variants import (Day, BASES, RULES, replay, orb_day, quiet_day,
    zvalue, fresh_book_gate, event_gate, risk_quantity, registry_hash,trade)
from src.continuous import causal_front_bars
from src.session_clock import leader_window, HOURS, CalendarUnavailable

def bars(start='2026-09-01',days=1):
    rows=[]
    for day in pd.date_range(start,periods=days):
        for m in range(420,1430):
            p=100+np.sin(m/40+day.day)*.5
            rows.append(dict(secid='TEST',begin=day+pd.Timedelta(minutes=m),open=p,high=p+.01,low=p-.01,close=p,volume=10))
    return pd.DataFrame(rows)

class ResearchTests(unittest.TestCase):
    def test_registry(self):
        self.assertEqual(len(RULES),25)
        self.assertEqual(len(set(r.key for r in RULES)),25)
        self.assertEqual(len(registry_hash()),64)

    def test_clock(self):
        self.assertEqual(HOURS['COFFEE'],(255,810))
        self.assertEqual(leader_window('COFFEE',date(2026,9,1)),(675,1230))
        with self.assertRaises(CalendarUnavailable):leader_window('COCOA',date(2026,10,28))

    def test_prefix_no_future_changes(self):
        b=bars(days=35);a,_=replay(b,'COFFEE')
        cutoff=pd.Timestamp('2026-09-25')
        b.loc[b.begin>=cutoff,['open','high','low','close']]*=2
        c,_=replay(b,'COFFEE')
        pd.testing.assert_frame_equal(a[a.date<'2026-09-25'].reset_index(drop=True),c[c.date<'2026-09-25'].reset_index(drop=True))

    def test_bar_close_is_known_next_minute(self):
        b=bars();d=Day(pd.Timestamp('2026-09-01'),b)
        old=d.before(660);b.loc[b.begin.dt.hour.eq(11)&b.begin.dt.minute.eq(0),'close']=999
        d2=Day(d.date,b)
        self.assertEqual(old,d2.before(660))
        self.assertEqual(d2.before(661),999)

    def test_no_execution_on_stale_price(self):
        b=bars();b=b[b.begin.dt.hour<11];d=Day(pd.Timestamp('2026-09-01'),b)
        self.assertIsNone(d.at(660))
        self.assertTrue(np.isnan(d.before(700,10)))

    def test_missing_exit_kept_and_flagged_not_silently_dropped(self):
        b=bars();b=b[b.begin.dt.hour<23];d=Day(pd.Timestamp('2026-09-01'),b)
        t=trade(d,BASES[0],660,660,100,1424,1,'scheduled')
        self.assertEqual(t['status'],'closed')
        self.assertEqual(t['exit_price_source'],'stale_last_proxy')
        self.assertGreater(t['exit_price_age_s'],0)
        d.strict_exit=True
        t=trade(d,BASES[0],660,660,100,1424,1,'scheduled')
        self.assertEqual(t['status'],'unresolved_exit')
        self.assertTrue(np.isnan(t['net']))

    def test_z_uses_only_past(self):
        h=list(range(20));v=zvalue(21,h)
        self.assertEqual(h,list(range(20)))
        self.assertAlmostEqual(v,(21-np.mean(h))/np.std(h,ddof=1))

    def test_unknown_data_gates(self):
        self.assertFalse(fresh_book_gate({}, {}, pd.Timestamp.now(tz='UTC')))
        self.assertFalse(event_gate([],pd.Timestamp('2026-09-01'),False))
        self.assertTrue(event_gate([],pd.Timestamp('2026-09-01'),True))
        self.assertFalse(event_gate([dict(time='2026-09-01T12:00',known_at='2026-09-01T08:00')],pd.Timestamp('2026-09-01T11:30'),True))

    def test_book_age_and_imbalance(self):
        q=dict(timestamp='2026-11-05T12:00Z',bid=1.400,ask=1.402,tick=.001)
        b=dict(bids=[(1.4,10)],asks=[(1.402,10)])
        self.assertTrue(fresh_book_gate(q,b,'2026-11-05T12:00:20Z'))
        self.assertFalse(fresh_book_gate(q,b,'2026-11-05T12:02Z'))
        b['bids']=[(1.4,100)]
        self.assertFalse(fresh_book_gate(q,b,'2026-11-05T12:00:20Z'))

    def test_risk_integer_zero(self):
        self.assertEqual(risk_quantity(5000,3000,100),0)
        self.assertEqual(risk_quantity(5000,1000,20),1)
        self.assertEqual(risk_quantity(5000,1000,float('nan')),0)

    def test_contract_selector_ignores_future_volume(self):
        b=bars(days=5);other=b.copy();other.secid='OTHER';other.volume=1
        b=pd.concat([b,other],ignore_index=True)
        a=causal_front_bars(b)
        last=b.begin.dt.normalize().max();b.loc[(b.begin.dt.normalize()==last)&b.secid.eq('OTHER'),'volume']=99999
        c=causal_front_bars(b)
        self.assertEqual(set(a[a.begin.dt.normalize()==last].secid),set(c[c.begin.dt.normalize()==last].secid))

    def test_orb_ambiguous_breakout_skips(self):
        b=bars();m=b.begin.dt.hour*60+b.begin.dt.minute
        b.loc[m.eq(930),['high','low']]=[110,90]
        d=Day(pd.Timestamp('2026-09-01'),b)
        self.assertEqual(orb_day(d,BASES[5],900,[]),[])

    def test_gap_stop_is_not_filled_at_trigger(self):
        b=bars();m=b.begin.dt.hour*60+b.begin.dt.minute
        b.loc[m.between(900,929),['open','high','low','close']]=[100,101,99,100]
        b.loc[m.eq(930),['open','high','low','close']]=[102,103,102,102]
        b.loc[m.eq(931),['open','high','low','close']]=[95,95,94,95]
        d=Day(pd.Timestamp('2026-09-01'),b);r=next(r for r in RULES if r.key=='oj_border')
        t=orb_day(d,r,900,[])[0]
        self.assertLess(t['exit'],95)
        self.assertEqual(t['reason'],'opposite_border')

    def test_rvol_cannot_see_breakout_bar_volume(self):
        b=bars();m=b.begin.dt.hour*60+b.begin.dt.minute
        b.loc[m.between(900,929),['open','high','low','close']]=[100,101,99,100]
        b.loc[m.eq(930),['open','high','low','close','volume']]=[102,103,102,102,1e9]
        d=Day(pd.Timestamp('2026-09-01'),b);r=next(r for r in RULES if r.key=='oj_pulse')
        self.assertEqual(orb_day(d,r,900,[np.full(1010,1e6)]*20),[])

if __name__=='__main__':unittest.main()
