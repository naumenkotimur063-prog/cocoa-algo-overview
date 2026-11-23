from pathlib import Path
import pandas as pd,numpy as np,sys
O=Path('reports/asset_selection_2026-11-05');d=pd.read_csv(O/'orange_daily.csv');paths={key:g.set_index('date').net for key,g in d.groupby('key')}
for f in (O/'trades').glob('ORANGE_*.csv'):
 t=pd.read_csv(f)
 if 'net' in t and len(t):paths[f.stem.removeprefix('ORANGE_')]=t.groupby('date').net.sum()
idx=pd.date_range('2025-06-10','2026-09-20');out=[];rng=np.random.default_rng(202611052)
for block in [5,20]:
 n=len(idx);ii=np.empty((5000,n),np.int32);ii[:,0]=rng.integers(n,size=5000)
 for j in range(1,n):ii[:,j]=np.where(rng.random(5000)<1/block,rng.integers(n,size=5000),(ii[:,j-1]+1)%n)
 for key,v in paths.items():
  v.index=pd.to_datetime(v.index);x=v.reindex(idx,fill_value=0).to_numpy();obs=x.mean();draw=(x-x.mean())[ii].mean(1);p=(1+(draw>=obs).sum())/5001;out.append(dict(key=key,block=block,p_raw=p))
a=pd.DataFrame(out)
for _,ix in a.groupby('block').groups.items():
 order=a.loc[ix].sort_values('p_raw').index;v=a.loc[order,'p_raw'].to_numpy()*np.arange(len(order),0,-1);a.loc[order,'p_holm_new_search']=np.minimum(1,np.maximum.accumulate(v))
a.to_csv(O/'orange_search_null_tests.csv',index=False)
print('Compared',len(paths),'configurations; new-search null tests saved')
# Cause/price checks for the new replay.
sys.path.insert(0,str(Path('reports').resolve()));from extend_asset_selection import orb_day
from src.specs import SPECS
z=np.full(1010,100.);h=z.copy();l=z.copy();tr=np.ones(1010,bool);h[60:90]=101.;l[60:90]=99.;oo=z.copy();oo[90]=105.;h[90]=106.;l[90]=104.
r=orb_day(oo,h,l,z,tr,SPECS['COCOA'],480,1424,30,False);assert len(r)==1 and r[0]['entry']>=105.
tr[:]=False;assert not orb_day(oo,h,l,z,tr,SPECS['COCOA'],480,1424,30,False)
ss=pd.Series(np.random.default_rng(3).normal(size=200));
def zs(x):return (x-x.shift().rolling(60,20).mean())/x.shift().rolling(60,20).std()
assert np.allclose(zs(ss)[:130],zs(ss[:130]),equal_nan=True)
assert len(pd.read_csv(O/'registry_coverage.csv'))==57
r=pd.read_csv(O/'orange_results.csv');q=r[(r.key=='quiet')&(r.period=='all')].iloc[0];assert q.trades==227 and abs(q.sum_pct-37.53384380669556)<1e-6
p=pd.read_csv(O/'price_finalists/price_bootstrap.csv');assert len(p)==30 and p.paths.eq(100).all()
(O/'validation.txt').write_text('PASS: gap-aware ORB entry; no fill on untraded minutes; causal z-prefix invariance; 57 registry records; 227-trade strict quiet baseline; 3 finalists x 10 regimes x100 paths.\n',encoding='utf8')
print('VALIDATION PASSED')
