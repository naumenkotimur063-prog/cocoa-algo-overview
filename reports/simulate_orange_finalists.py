"""Price-path sensitivity of newly compared Orange finalists, using the prior frozen generator."""
from pathlib import Path
import sys,inspect,json,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'reports'))
import run_bootstrap_analysis as B
from extend_asset_selection import orb_day
B.OUT=ROOT/'reports/asset_selection_2026-11-05/price_finalists';B.OUT.mkdir(exist_ok=True)
B.MODELS=[('ТИШИНА','ORANGE'),('ТИШИНА 1.5','ORANGE'),('ORB 30','ORANGE')];B.P=100
src=inspect.getsource(B.passive).replace('def passive(', 'def passive15(').replace('ref*1.01','ref*1.015').replace('ref*.99','ref*.985');exec(src,B.__dict__)
s=inspect.getsource(B.price_bootstrap).replace("for asset in ['COCOA','COFFEE','ORANGE']:","for asset in ['ORANGE']:")
needle="elif name=='ЗАКАТ':"
insertion="""elif name=='ТИШИНА 1.5' and openm>0:
        rr=passive15(O,Hh,L,C,traded,sp,540,openm-60,openm-1,cfg.get('depth',2),cfg.get('extra',0.))
       elif name=='ORB 30' and openm>0 and cal[ci].weekday()<5:
        rr=[r['net'] for r in orb_day(O,Hh,L,C,traded,sp,openm,1424,30,False,cfg.get('extra',0.))]
       """+needle
assert needle in s;s=s.replace(needle,insertion)
B.__dict__['orb_day']=orb_day
exec(compile(s,'<Orange finalist paths>','exec'),B.__dict__)
(B.OUT/'config.json').write_text(json.dumps({'seed':B.SEED,'paths':B.P,'models':B.MODELS,'scenarios':B.SCENARIOS},ensure_ascii=False,indent=2),encoding='utf8')
B.price_bootstrap()
print('COMPLETE',flush=True)
