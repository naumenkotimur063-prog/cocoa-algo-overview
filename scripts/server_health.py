"""Read-only structural check. --broker authenticates with trading disabled."""
import argparse
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--broker',action='store_true')
    args=parser.parse_args()
    from src.dawn_variants import VARIANTS
    import pandas as pd
    problems=[]
    for variant in VARIANTS.values():
        file=ROOT/'data'/f"dawn{variant['sfx']}_journal.csv"
        if file.exists():
            d=pd.read_csv(file)
            duplicates=int(d.duplicated(['date','asset']).sum())
            print(f'{file.name}: {len(d)} rows, duplicates={duplicates}, latest={d.date.max()}')
            if duplicates:
                problems.append(file.name+': duplicate daily records')
    for file in sorted((ROOT/'data').glob('*_state.json')):
        try:
            state=json.loads(file.read_text(encoding='utf8'))
            if state.get('uncertain'):
                problems.append(file.name+': unresolved trading operation')
        except (OSError,ValueError):
            problems.append(file.name+': corrupt JSON')
    if args.broker:
        from src.finam import FinamClient
        client=FinamClient(allow_trading=False)
        accounts=client.session_details()['account_ids']
        print(f'Broker authentication OK; accessible accounts={len(accounts)}; trading disabled')
        for account in accounts:
            positions=client.account(account).get('positions',[])
            orders=client.orders(account).get('orders',[])
            print(f'Account read OK: position rows={len(positions)}, order rows={len(orders)}')
            if orders:
                print('Order schema fields:',','.join(sorted(orders[0])))
            if positions:
                print('Position schema fields:',','.join(sorted(positions[0])))
    print('Structural health OK' if not problems else '\n'.join(problems))
    raise SystemExit(bool(problems))


if __name__=='__main__':
    main()
