"""Index all workspace files without exposing credentials or running research mains."""
from pathlib import Path
import ast
import csv
import hashlib
import json
import subprocess
import pyarrow.parquet as pq
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/all_strategies_2026-11-04'
OUT.mkdir(exist_ok=True)
rows=[]
modules=[]
tables=[]
seen={}
text_ext={'.py','.md','.txt','.json','.csv','.log','.html','.cmd','.sh','.service','.timer','.toml','.yaml','.yml'}
for path in sorted(ROOT.rglob('*')):
    if not path.is_file():
        continue
    rel=path.relative_to(ROOT)
    if any(part in {'.git','__pycache__','.venv','venv','node_modules'} for part in rel.parts) or rel.is_relative_to(OUT.relative_to(ROOT)):
        continue
    row={'path':str(rel),'bytes':path.stat().st_size,'kind':'other','status':'','sha256':''}
    if path.name.startswith('.env') or path.suffix.lower() in {'.pem','.key'}:
        row.update(kind='credentials_or_template',status='content deliberately excluded')
        rows.append(row)
        continue
    raw=path.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    row['sha256']=digest
    row['identical_to']=seen.get(digest,'')
    seen.setdefault(digest,str(rel))
    if path.suffix=='.parquet':
        pf=pq.ParquetFile(path)
        meta={'path':str(rel),'rows':pf.metadata.num_rows,'columns':pf.schema_arrow.names}
        dates=[c for c in ['begin','date','day','ts','timestamp'] if c in pf.schema_arrow.names]
        for col in dates[:2]:
            series=pf.read(columns=[col]).to_pandas()[col].dropna()
            meta[col+'_min']=str(series.min()) if len(series) else None
            meta[col+'_max']=str(series.max()) if len(series) else None
        tables.append(meta)
        row.update(kind='parquet',status='schema, row count and date ranges inspected')
    elif path.suffix.lower() in text_ext or path.name in {'.gitignore','.gitattributes'}:
        source=raw.decode('utf-8-sig',errors='replace')
        row.update(kind='text',status='full text read',lines=len(source.splitlines()))
        if path.suffix=='.py':
            try:
                tree=ast.parse(source)
                info={'path':str(rel),'doc':ast.get_docstring(tree) or '',
                      'functions':[(n.name,n.lineno) for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef))],
                      'result_evidence':[(i,s) for i,s in enumerate(source.splitlines(),1)
                                         if any(k in s.lower() for k in ['подтверж','отверг','итоги','результат','гипотез','стратег','train','test'])]}
                if not rel.is_relative_to(Path('reports')):
                    modules.append(info)
                row.update(kind='python',status='full text read and AST parsed')
            except SyntaxError as e:
                row['status']=f'AST error: {e}'
        elif path.suffix=='.csv':
            try:
                df=pd.read_csv(path)
                tables.append({'path':str(rel),'rows':len(df),'columns':list(df.columns)})
                row.update(kind='csv',status='all rows parsed')
            except Exception as e:
                row['status']=f'full text read; CSV parse issue: {type(e).__name__}'
    else:
        row.update(kind='binary_or_archive',status='hash and size inspected; generated package')
    rows.append(row)

pd.DataFrame(rows).to_csv(OUT/'files.csv',index=False)
(OUT/'modules.json').write_text(json.dumps(modules,ensure_ascii=False,indent=2),encoding='utf8')
(OUT/'tables.json').write_text(json.dumps(tables,ensure_ascii=False,indent=2),encoding='utf8')
sections=[]
for m in modules:
    sections.append(f"## {m['path']}\n\n{m['doc']}\n\nDefinitions: "+', '.join(f'{n}:{line}' for n,line in m['functions']))
(OUT/'source_catalog.md').write_text('\n\n'.join(sections),encoding='utf8')
history=subprocess.check_output(['git','log','--all','--date=short','--format=%h %ad %s'],cwd=ROOT).decode('utf8')
(OUT/'git_history.txt').write_text(history,encoding='utf8')
paths=subprocess.check_output(['git','log','--all','--format=','--name-only'],cwd=ROOT).decode('utf8')
deleted=sorted({p for p in paths.splitlines() if p.endswith('.py') and not (ROOT/p).exists()})
(OUT/'historical_paths.json').write_text(json.dumps(deleted,ensure_ascii=False,indent=2),encoding='utf8')
print('Files',len(rows),'unique contents',len(seen),'canonical Python modules',len(modules),'data tables',len(tables))
print('Historical Python paths absent from current tree:',deleted)
print('Problems:',[(r['path'],r['status']) for r in rows if 'error' in r['status'].lower() or 'issue' in r['status'].lower()])
