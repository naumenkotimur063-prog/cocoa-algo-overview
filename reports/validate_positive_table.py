from pathlib import Path
import pandas as pd,html
O=Path('reports/positive_strategies_2026-11-05');a=pd.read_csv(O/'positive_strategies.csv')
s='<meta charset="utf-8"><title>Положительные стратегии</title><style>body{font:15px system-ui;margin:28px;color:#18212b}table{border-collapse:collapse;font-size:13px}th,td{padding:9px;border:1px solid #ccd3da;white-space:nowrap}th{position:sticky;top:0;background:#eaf0f5}tr:nth-child(even){background:#f7f9fb}section{overflow:auto;max-height:75vh}p{max-width:1100px}</style><h1>Стратегии с положительной средней</h1><p>Срез: 4 ноября 2026. Проценты от номинала, не от депозита. Годовой темп — линейное приведение результата к 365 календарным дням, не прогноз. Шарп: дневные результаты с нулевыми календарными днями, √365, безрисковая ставка 0. Худшая/лучшая — отдельная сделка. Положительная худшая означает отсутствие убыточных сделок в выборке.</p><p>Бэктест, наблюдавшийся форвард и реконструкция разделены; разные таблицы нельзя складывать. CSV содержит дополнительные рублёвые показатели форварда. Полные методы и ограничения: table_ru.md.</p>'
for kind,g in a.groupby(a.columns[2],sort=False):s+='<h2>'+html.escape(kind)+'</h2><section>'+g.to_html(index=False,float_format=lambda x:f'{x:.3f}',na_rep='—')+'</section>'
(O/'table.html').write_text(s,encoding='utf-8')
b=pd.read_csv('data/backtest_all/summary.csv')
for i in range(9):
 r=a.iloc[i];v=b[b.iloc[:,1].str.startswith(r.iloc[0]+' / ')];v=v[v.iloc[:,1].str.contains('какао' if r.iloc[1]=='Какао' else 'кофе')]
 assert len(v)==1
 assert int(r.iloc[5])==int(v.iloc[0]['сделок'])
 assert abs(r.iloc[9]-v.iloc[0]['итог_%'])<1e-7
print('Validated all 9 Dawn historical counts and totals; HTML and CSV ready.')
print(a.iloc[:15,[0,1,5,6,7,8,9,10,11]].to_string(index=False))
