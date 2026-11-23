from pathlib import Path
import sys,pandas as pd,numpy as np
sys.path.insert(0,str(Path('reports').resolve()));import run_bootstrap_analysis as b
asset='ORANGE';g,a,cal,donor,w,*_=b.prepare(asset)
old=pd.concat([pd.read_csv('reports/final_analysis_2026-11-05/passive_ТИШИНА_ORANGE_'+p+'.csv') for p in ['before_2026','2026']])
rows=[]
for ii,day in enumerate(g.days):
 if w[ii,0]<=0:continue
 rr=b.passive(a['O'][ii],a['H'][ii],a['L'][ii],a['C'][ii],a['traded'][ii],g.spec,540,w[ii,0]-60,w[ii,0]-1)
 oo=old[old.date==str(day.date())]
 if len(rr)!=len(oo) or abs(sum(rr)-oo.net.sum())>1e-8:
  rows.append({'date':str(day.date()),'replay_n':len(rr),'reference_n':len(oo),'replay_total':sum(rr),'reference_total':oo.net.sum(),'reference_exit_traded':','.join(str(bool(g.traded[int(x)])) for x in oo.exit_i),'reference_exit_after_cutoff':','.join(str(g.M[int(x)]>=w[ii,0]) for x in oo.exit_i)})
pd.DataFrame(rows).to_csv(b.OUT/'replay_orange_differences.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
