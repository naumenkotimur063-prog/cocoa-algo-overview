from pathlib import Path
import pandas as pd,numpy as np
O=Path('reports/asset_selection_2026-11-05')
p=pd.read_csv('reports/positive_strategies_2026-11-05/positive_strategies.csv');p=p[p.iloc[:,2]=='Бэктест'].copy();p=p[p.iloc[:,1].isin(['Кофе','Какао'])]
p['pareto_sharpe_annual']=True
for asset,g in p.groupby(p.columns[1]):
 for i,r in g.iterrows():
  dominated=((g.iloc[:,7]>=r.iloc[7])&(g.iloc[:,8]>=r.iloc[8])&((g.iloc[:,7]>r.iloc[7])|(g.iloc[:,8]>r.iloc[8]))).any()
  p.loc[i,'pareto_sharpe_annual']=not dominated
p.to_csv(O/'coffee_cocoa_candidates.csv',index=False,encoding='utf-8-sig')
# Source/source dates, result and observed evidence for all 57 registry records.
r=pd.read_csv(O/'registry_coverage.csv');r.loc[r.id.str.startswith('A'),'orange_disposition']='all five Ambush side rules transferred to Orange with original .4%/60min parameters; results in strict_comparisons.csv'
r.loc[r.id.isin(['N01','N02']),'orange_disposition']='original ORB grid and additional conservative gap-aware replay; 8 strict variants for each of Orange/cocoa/coffee'
r.to_csv(O/'registry_coverage.csv',index=False,encoding='utf-8-sig')
print(p.iloc[:,[0,1,7,8,-1]].to_json(orient='records',force_ascii=True))
