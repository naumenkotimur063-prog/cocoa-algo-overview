import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from src import live_exec as live
from src.finam import FinamError


class FakeFinam:
    def __init__(self, **kwargs):
        self.position = 0
        self.active = []
        self.history = []
        self.sent = []
        self.fail_account = False
        self.fail_orders = False
        self.fail_send = False
        self.fail_cancel = False
        self.no_fill = False

    def session_details(self):
        return {'account_ids': ['test']}

    def orders(self, account):
        if self.fail_orders:
            raise FinamError('unavailable')
        return {'orders': self.active}

    def account(self, account):
        if self.fail_account:
            raise FinamError('unavailable')
        return {'positions': [{'symbol':'CC@test', 'quantity':{'value':str(self.position)}}]}

    def place_order(self, account, order):
        self.sent.append(order)
        if self.fail_send:
            raise FinamError('timeout after acceptance possible')
        oid = str(len(self.sent))
        if order['type'] == 'ORDER_TYPE_MARKET' and not self.no_fill:
            side = 1 if order['side']=='SIDE_BUY' else -1
            self.position += side
            self.history.append({'trade_id':oid, 'order_id':oid, 'size':{'value':'1'},
                'price':{'value':'100'},'timestamp':'2026-11-04T08:00:00Z'})
        else:
            self.active.append({'order_id':oid, 'order':order, 'status':'ORDER_STATUS_NEW'})
        return {'order_id':oid}

    def cancel_order(self, account, oid):
        if self.fail_cancel:
            raise FinamError('cancel timeout')
        self.active = [o for o in self.active if o['order_id'] != oid]

    def order(self, account, oid):
        return {'status':'ORDER_STATUS_NEW' if any(o['order_id']==oid for o in self.active) else 'ORDER_STATUS_CANCELED'}

    def _request(self, *args, **kwargs):
        return {'trades': self.history}


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = FakeFinam()
        for patcher in [patch.object(live,'DATA',Path(self.tmp.name)),
                        patch.object(live,'STOP_FILE',Path(self.tmp.name)/'STOP'),
                        patch.object(live,'FinamClient',return_value=self.fake),
                        patch.object(live,'CONFIRM_TIMEOUT',0),
                        patch.dict('os.environ',{'LIVE_ARMED':'yes'})]:
            patcher.start()
            self.addCleanup(patcher.stop)
        self.br = live.Broker('test',lambda *args:None,account_id='test')
        self.addCleanup(self.br.close)

    def test_unknown_positions_or_orders_block_entry(self):
        for field in ['fail_account','fail_orders']:
            setattr(self.fake,field,True)
            with self.assertRaises(live.LiveBlocked):
                self.br.enter_market('CC@test',1)
            setattr(self.fake,field,False)
        self.assertEqual(self.fake.sent,[])

    def test_nested_active_order_blocks_start(self):
        self.fake.active=[{'order_id':'existing','order':{'symbol':'CC@test'},'status':'ORDER_STATUS_NEW'}]
        with self.assertRaises(live.LiveBlocked):
            self.br.assert_flat(['CC@test'])

    def test_full_position_closed_one_confirmed_contract_at_a_time(self):
        for quantity in [3,-4]:
            self.fake.position=quantity
            count=len(self.fake.sent)
            self.br.flatten(['CC@test'])
            self.assertEqual(self.fake.position,0)
            self.assertEqual(len(self.fake.sent)-count,abs(quantity))

    def test_stop_does_not_prevent_exits(self):
        self.fake.position=2
        live.STOP_FILE.touch()
        self.br.flatten(['CC@test'])
        self.assertEqual(self.fake.position,0)
        with self.assertRaises(live.LiveBlocked):
            self.br.limit('CC@test',1,90)

    def test_lost_send_response_survives_restart_without_duplicate(self):
        self.fake.fail_send=True
        with self.assertRaises(live.LiveBlocked):
            self.br.limit('CC@test',1,90)
        self.assertTrue(json.loads(self.br.state_path.read_text())['uncertain'])
        self.br.close()
        other=live.Broker('another',lambda *a:None,account_id='test')
        try:
            with self.assertRaises(live.LiveBlocked):
                other.limit('CC@test',1,90)
            with self.assertRaises(live.LiveBlocked):
                other.flatten(['CC@test'])
        finally:
            other.close()
        self.assertEqual(len(self.fake.sent),1)

    def test_cancel_failure_preserves_local_order(self):
        oid=self.br.limit('CC@test',1,90)
        before=json.loads(json.dumps(self.br.state))
        self.fake.fail_cancel=True
        with self.assertRaises(live.LiveBlocked):
            self.br.cancel(oid)
        self.assertEqual(before,self.br.state)

    def test_unconfirmed_market_exit_is_not_repeated(self):
        self.fake.position=3
        self.fake.no_fill=True
        with self.assertRaises(live.LiveBlocked):
            self.br.flatten(['CC@test'])
        self.assertEqual(len(self.fake.sent),1)
        self.assertEqual(self.fake.position,3)

    def test_account_lock_excludes_other_process_instances(self):
        with self.assertRaises(live.LiveBlocked):
            live.Broker('another',lambda *a:None,account_id='test')

    def test_same_day_market_entry_not_repeated_after_flatten(self):
        self.br.enter_market('CC@test',1)
        self.br.flatten(['CC@test'])
        with self.assertRaises(live.LiveBlocked):
            self.br.enter_market('CC@test',1)
        self.assertEqual(len(self.fake.sent),2)

    def test_missing_fill_never_becomes_quote_price(self):
        self.fake.no_fill=True
        with self.assertRaises(live.LiveBlocked):
            self.br.enter_market('CC@test',1)
        self.assertEqual(len(self.fake.sent),1)

    def test_partial_fill_and_duplicate_events(self):
        self.fake.history=[{'trade_id':'a','order_id':'x','size':{'value':'.5'},
            'price':{'value':'100'},'timestamp':'2026-11-04T08:00:00Z'}]
        with self.assertRaises(live.LiveBlocked):
            self.br.fill_of('x')
        self.fake.history[0]['size']['value']='1'
        self.fake.history.append(dict(self.fake.history[0]))
        self.assertEqual(self.br.fill_of('x')[0],100)

    def test_persist_failure_prevents_any_network_write(self):
        with patch.object(live,'atomic_json',side_effect=OSError('disk full')):
            with self.assertRaises(live.LiveBlocked):
                self.br.limit('CC@test',1,90)
        self.assertEqual(self.fake.sent,[])

    def test_stop_while_holding_closes_without_needing_quotes(self):
        from src.live_session import run_market_session
        from src.specs import SPECS
        with patch('src.live_session.minute_now',return_value=660), \
             patch('src.live_session.time.sleep',side_effect=lambda _:live.STOP_FILE.touch()):
            result=run_market_session(self.br,'CC@test',SPECS['COCOA'],lambda:1,660,1424)
        self.assertEqual(self.fake.position,0)
        self.assertEqual(len(self.fake.sent),2)
        self.assertEqual(result['entry_price'],100)
        self.assertEqual(result['exit_price'],100)
        self.assertLess(result['pnl_rub'],0)

    def test_keyboard_interrupt_after_entry_closes_position(self):
        from src.live_session import run_market_session
        from src.specs import SPECS
        with patch('src.live_session.minute_now',return_value=660), \
             patch('src.live_session.time.sleep',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                run_market_session(self.br,'CC@test',SPECS['COCOA'],lambda:1,660,1424)
        self.assertEqual(self.fake.position,0)

    def test_failed_signal_does_not_send_opposite_order(self):
        from src.live_session import run_market_session
        from src.specs import SPECS
        with patch('src.live_session.minute_now',return_value=660):
            with self.assertRaises(FinamError):
                run_market_session(self.br,'CC@test',SPECS['COCOA'],
                    lambda:(_ for _ in ()).throw(FinamError('unavailable')),660,1424)
        self.assertEqual(self.fake.sent,[])


if __name__=='__main__':
    unittest.main()
