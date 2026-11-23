import importlib.util
import sys
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
import pandas as pd
from src.storage import append_csv
from src.session_clock import leader_window
from src.continuous import causal_front_bars


def append_worker(path, start):
    for i in range(start,start+5):
        append_csv(Path(path),[{'id':i,'value':i}],['id','value'],['id'],['id'])


def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).resolve().parents[1]/'scripts'/f'{name}.py')
    module=importlib.util.module_from_spec(spec)
    with patch.object(sys,'argv',[name]):
        spec.loader.exec_module(module)
    return module


class StrategyTests(unittest.TestCase):
    def test_future_volume_cannot_change_morning_contract(self):
        bars=pd.DataFrame({'begin':pd.to_datetime(['2026-11-02 10:00','2026-11-02 10:00',
                         '2026-11-03 10:00','2026-11-03 10:00']),
                         'secid':['A','B','A','B'],'volume':[100,1,1,999999]})
        selected=causal_front_bars(bars)
        self.assertEqual(selected.secid.tolist(),['A'])

    def test_dst_and_shared_noon_range(self):
        noon=load('noon_live')
        self.assertEqual(leader_window('COCOA',date(2026,10,23)),(705,1230))
        self.assertEqual(leader_window('COCOA',date(2026,11,3)),(765,1290))
        self.assertEqual(noon.range_minutes(date(2026,11,3)),(765,825))

    def test_transition_week_requires_explicit_exchange_notice(self):
        from src.session_clock import CalendarUnavailable
        with self.assertRaises(CalendarUnavailable):
            leader_window('COCOA',date(2026,10,28))
        dusk=load('dusk_live')
        with patch.object(dusk,'MORNING',True):
            self.assertEqual(dusk.windows('COCOA',date(2026,10,31)),(540,1410,1424))

    def test_target_after_morning_close_is_not_used(self):
        dusk=load('dusk_live')
        day=date(2026,9,9)
        times=pd.date_range('2026-09-09 08:59','2026-09-09 23:44',freq='min')
        b=pd.DataFrame({'begin':times,'secid':'CCX6','close':102.,'high':102.,'low':102.})
        b.loc[b.begin<pd.Timestamp('2026-09-09 09:10'),['close','high','low']]=100.
        b.loc[b.begin==pd.Timestamp('2026-09-09 09:10'),'high']=102.
        b.loc[b.begin>=pd.Timestamp('2026-09-09 14:06'),'low']=99.
        with patch.object(dusk,'MORNING',True):
            rows=dusk.reconstruct('COCOA',b,day,set(),datetime(2026,9,10))
        first=next(r for r in rows if r['slot_at']=='2026-09-09T09:00:00')
        self.assertEqual(first['side'],-1)
        self.assertEqual(first['exit_at'],'2026-09-09T11:44:00')
        self.assertLess(first['pnl_rub'],0)
        self.assertNotEqual(first['how'],'цель')

    def test_incomplete_reconstruction_window_is_not_published(self):
        dusk=load('dusk_live')
        b=pd.DataFrame({'begin':pd.date_range('2026-09-09 08:59','2026-09-09 10:30',freq='min'),
                        'secid':'CCX6','close':100.,'high':102.,'low':99.})
        with patch.object(dusk,'MORNING',True):
            self.assertEqual(dusk.reconstruct('COCOA',b,date(2026,9,9),set(),datetime(2026,9,9,10,31)),[])

    def test_quote_after_deadline_cannot_fill(self):
        dusk=load('dusk_live')
        at=datetime(2026,11,4,9)
        c={'side':0,'level_up':101,'level_dn':99,'_deadline':at+timedelta(minutes=60)}
        row=dusk.poll_cycle(c,110,111,110,at+timedelta(minutes=61))
        self.assertEqual(row['side'],0)

    def test_backfill_never_overwrites_measured_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'journal.csv'
            columns=['date','value']
            append_csv(p,[{'date':'2026-11-03','value':42}],columns,['date'],['date'])
            append_csv(p,[{'date':'2026-11-03','value':99},{'date':'2026-11-04','value':10}],columns,['date'],['date'])
            d=pd.read_csv(p)
            self.assertEqual(d.value.tolist(),[42,10])

    def test_parallel_writers_do_not_lose_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'journal.csv'
            with ProcessPoolExecutor(max_workers=3) as pool:
                futures=[pool.submit(append_worker,str(path),start) for start in [0,5,10]]
                for future in futures:
                    future.result(timeout=30)
            frame=pd.read_csv(path)
            self.assertEqual(sorted(frame.id.tolist()),list(range(15)))

    def test_live_signal_must_not_use_delayed_iss_on_finam_failure(self):
        from src import strategy
        bars=pd.DataFrame({'date':[pd.Timestamp(date.today())],'secid':['CCX6']})
        with patch('src.marketdata.finam_candles',side_effect=RuntimeError('network failure')):
            with self.assertRaises(RuntimeError):
                strategy._today_from_finam(bars,require_finam=True)

    def test_m1_requests_never_exceed_one_day(self):
        from src.marketdata import finam_candles
        class Client:
            def bars(self,symbol,tf,start,end):
                self.asserted=(pd.Timestamp(end)-pd.Timestamp(start)).total_seconds()<=86400
                if not self.asserted:
                    raise AssertionError('oversized request')
                return {'bars':[]}
        finam_candles('CCX6','2026-11-01','2026-11-03',client=Client())

    def test_late_market_open_is_still_observed_after_twenty_minutes(self):
        dusk=load('dusk_live')
        clock=[datetime(2026,11,3,8,55)]
        class Clock(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock[0]
        class Day(date):
            @classmethod
            def today(cls):
                return date(2026,11,3)
        class Client:
            def last_quote(self,symbol):
                return {'quote':{'age':99999 if clock[0].hour==9 and clock[0].minute<35 else 0,
                    'last':{'value':'100'},'bid':{'value':'99.9'},'ask':{'value':'100.1'}}}
        rows=[]
        with patch.object(dusk,'MORNING',True), patch.object(dusk,'ASSETS',['COCOA']), \
             patch.object(dusk,'date',Day), patch.object(dusk,'datetime',Clock), \
             patch.object(dusk,'FinamClient',Client), patch.object(dusk,'front_symbol',return_value='CC@test'), \
             patch.object(dusk,'read_state',return_value={}), patch.object(dusk,'write_state'), \
             patch.object(dusk,'log'), patch.object(dusk,'quote_age',side_effect=lambda q:q['age']), \
             patch.object(dusk,'append_journal',side_effect=lambda r:rows.extend(r)), \
             patch.object(dusk.time,'sleep',side_effect=lambda _:clock.__setitem__(0,clock[0]+timedelta(minutes=5))):
            dusk.cmd_session()
        self.assertTrue(rows)
        self.assertGreaterEqual(min(r['slot_at'] for r in rows),'2026-11-03T09:35:00')


if __name__=='__main__':
    unittest.main()
