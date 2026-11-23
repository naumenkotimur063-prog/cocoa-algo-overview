"""Prepare an isolated paper observer bundle without configuration secrets."""
from pathlib import Path
import sys, shutil, json, hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from reports.run_variant_experiments import datasets,OUT
from src.research_variants import registry_hash

dest=OUT/'forward_bundle';(dest/'src').mkdir(parents=True,exist_ok=True);(dest/'scripts').mkdir(exist_ok=True)
obs=dest/'data/research_variants/forward';obs.mkdir(parents=True,exist_ok=True)
for name in ['__init__.py','finam.py','storage.py','specs.py','session_clock.py','research_variants.py','research_forward.py','research_contracts.py','research_news.py']:
    p=ROOT/'src'/name
    if p.exists():shutil.copy2(p,dest/'src'/name)
shutil.copy2(ROOT/'scripts/research_forward_variants.py',dest/'scripts/research_forward_variants.py')
(dest/'config').mkdir(exist_ok=True)
if (ROOT/'config/ice_sessions.json').exists():shutil.copy2(ROOT/'config/ice_sessions.json',dest/'config/ice_sessions.json')
for asset,source,b in datasets():
    if source!='recent_causal':continue
    b=b[b.begin>=b.begin.max().normalize()-pd.Timedelta(days=150)]
    b.to_parquet(obs/f'{asset}_warmup.parquet',index=False)
(dest/'registry.json').write_text(json.dumps({'registry_hash':registry_hash()},indent=2),encoding='utf8')
print(dest)
