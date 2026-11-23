from pathlib import Path
import sys,numpy as np,pandas as pd
sys.path.insert(0,str(Path('reports').resolve()))
import run_bootstrap_analysis as b
from src.specs import SPECS
checks=[]
for asset in ['COCOA','COFFEE','ORANGE']:
 g,a,cal,donor,w,base,prev,rv=b.prepare(asset)
 for family in ['ТИШИНА','ЗАКАТ','ТИШИНА полный выходной']:
  if family=='ЗАКАТ' and asset=='ORANGE':continue
  sums=[]
  for ii in range(len(g.days)):
   if family=='ТИШИНА':
    if w[ii,0]<=0:continue
    lo,hi,end=540,w[ii,0]-60,w[ii,0]-1
   elif family=='ЗАКАТ':lo,hi,end=g.ice_close[ii],1410,1424
   else:
    if g.days[ii].weekday()<5:continue
    lo,hi,end=540,1410,1424
   sums.extend(b.passive(a['O'][ii],a['H'][ii],a['L'][ii],a['C'][ii],a['traded'][ii],SPECS[asset],lo,hi,end))
  p=pd.read_csv('reports/final_analysis_2026-11-05/passive_backtest.csv');old=p[(p.family==family)&(p.asset==asset)&(p.selection=='one_pair')]
  checks.append(dict(asset=asset,family=family,replay_trades=len(sums),reference_trades=int(old.trades.sum()),replay_total=sum(sums),reference_total=old.sum_pct.sum()))
# A first-sided limit, then target after fill; no invented fill on a no-trade bar.
nm=1010;C=np.full(nm,100.);O=C.copy();H=C.copy();L=C.copy();tr=np.ones(nm,dtype=bool)
L[121]=98.;H[122]=101.
r=b.passive(O,H,L,C,tr,SPECS['COCOA'],540,545,600)
assert len(r)==1 and r[0]>0
tr[:]=False;assert not b.passive(O,H,L,C,tr,SPECS['COCOA'],540,545,600)
ix=b.indices(np.random.default_rng(1),20,50,100,5);assert ix.shape==(100,50) and ix.min()>=0 and ix.max()<20
pd.DataFrame(checks).to_csv(b.OUT/'replay_validation.csv',index=False)
print(pd.DataFrame(checks).to_string(index=False))
