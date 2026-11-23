from pathlib import Path
import pandas as pd,numpy as np
O=Path('reports/positive_strategies_2026-11-05');O.mkdir(exist_ok=True)
F=Path('reports/final_analysis_2026-11-05');rows=[]
def add(name,asset,kind,t,lo,hi,rub=None,notes=''):
 t=t.dropna(subset=['ret']).copy()
 if not len(t) or t.ret.mean()<=0:return
 lo=pd.Timestamp(lo);hi=pd.Timestamp(hi);days=(hi-lo).days+1
 daily=t.groupby('date').ret.sum();daily.index=pd.to_datetime(daily.index)
 daily=daily.reindex(pd.date_range(lo,hi),fill_value=0)
 sd=daily.std(ddof=1)
 r={'Стратегия':name,'Актив':asset,'Тест':kind,'С':str(lo.date()),'По':str(hi.date()),'Сделок':len(t),'Средняя на сделку, %':t.ret.mean(),'Годовой темп, % номинала':t.ret.sum()*365/days,'Шарп':daily.mean()/sd*np.sqrt(365) if sd>0 else np.nan,'Общий результат, % номинала':t.ret.sum(),'Худшая сделка, %':t.ret.min(),'Лучшая сделка, %':t.ret.max(),'Средняя на сделку, ₽':np.nan,'Годовой темп, ₽':np.nan,'Общий результат, ₽':np.nan,'Худшая сделка, ₽':np.nan,'Лучшая сделка, ₽':np.nan,'Примечание':notes}
 if rub is not None:
  x=t['rub1'];r.update({'Средняя на сделку, ₽':x.mean(),'Годовой темп, ₽':x.sum()*365/days,'Общий результат, ₽':x.sum(),'Худшая сделка, ₽':x.min(),'Лучшая сделка, ₽':x.max()})
 rows.append(r)
b=pd.read_csv('data/backtest_all/summary.csv');d=pd.read_csv('data/backtest_all/daily.csv',index_col=0)
for _,r in b.iterrows():
 name=r['модель']
 if r['семейство']!='РАССВЕТ' or name not in d:continue
 v=d[name].dropna();t=pd.DataFrame({'date':v.index,'ret':v.values});t=t[t.ret!=0]
 add(name.split(' / ')[0],'Какао' if 'какао' in name else 'Кофе','Бэктест',t,r['с'],r['по'],notes='Сохранённая история прежних правил; одна сделка на день. Шарп пересчитан единообразно.')
p=pd.read_csv(F/'passive_backtest.csv')
for family in ['ТИШИНА','ЗАКАТ','ТИШИНА полный выходной']:
 for asset in ['COCOA','COFFEE','ORANGE']:
  files=[F/f'passive_{family}_{asset}_{per}.csv' for per in ['before_2026','2026']]
  if not all(x.exists() for x in files):continue
  t=pd.concat([pd.read_csv(x) for x in files],ignore_index=True).rename(columns={'net':'ret','date':'date'})
  x=p[(p.family==family)&(p.asset==asset)&(p.selection=='one_pair')]
  add(family,{'COCOA':'Какао','COFFEE':'Кофе','ORANGE':'Апельсиновый сок'}[asset],'Бэктест',t,x.from_date.min(),x.to_date.max(),notes='Новый общий пересчёт, одна пара заявок; front-only история. Выходной режим — подрежим Тишины.')
n=pd.read_csv(F/'normalized_cycles.csv');n=n[n.valid & n.closed_trade & n.day.le('2026-11-04')].copy();n['ret']=n.pct;n['date']=n.day
for kind,lo,source,seq in [('Форвард наблюдавшийся','2026-09-21','shadow',True),('Журнал + реконструкция','2026-09-08',None,True),('Форвард все перекрывающиеся циклы','2026-09-21','shadow',False)]:
 t=n[n.day.ge(lo)]
 if source:t=t[t['mode']==source]
 if seq:t=t[t.sequential]
 else:t=t[t.strategy.isin(['ТИШИНА','ЗАКАТ'])]
 for (name,asset),g in t.groupby(['strategy','asset'],sort=False):
  add(name,{'COCOA':'Какао','COFFEE':'Кофе','ORANGE':'Апельсиновый сок'}[asset],kind,g,lo,'2026-11-04',True,'Последовательная проекция исходного журнала.' if seq else 'Перекрывающиеся позиции: один контракт В КАЖДОМ цикле; не результат одного контракта счёта.')
a=pd.DataFrame(rows);a.to_csv(O/'positive_strategies.csv',index=False,encoding='utf-8-sig')
def table(df):
 cols=['Стратегия','Актив','Сделок','Средняя на сделку, %','Годовой темп, % номинала','Шарп','Общий результат, % номинала','Худшая сделка, %','Лучшая сделка, %']
 x=df[cols].copy()
 for c in cols[3:]:x[c]=x[c].map(lambda v:'—' if pd.isna(v) else f'{v:.3f}')
 return '| '+' | '.join(cols)+' |\n|'+'|'.join(['---']*len(cols))+'|\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in x.itertuples(index=False,name=None))
text='''# Стратегии с положительной средней на сделку

Срез закрытых наблюдений: 04.11.2026. Исторические периоды указаны в CSV/XLSX. Стратегия включена в соответствующую таблицу, если её средняя после модели издержек положительна; положительный бэктест не означает положительного форварда. Поэтому один вариант может присутствовать в нескольких таблицах.

Все проценты — от номинала сделки, не доходность капитала или ГО. Годовой темп = сумма процентов × 365 / число календарных дней полного окна. Это линейная нормировка частоты и результата, не прогноз и не CAGR. Короткий форвард может давать особенно нестабильную годовую оценку.

Шарп пересчитан одинаково: средняя дневная сумма процентов / её выборочное стандартное отклонение × √365, с нулевыми календарными днями внутри окна и нулевой безрисковой ставкой. Поэтому он отличается от прежней сводки с √252. Худшая и лучшая — отдельные сделки, не просадка. Если все сделки прибыльны, худшая сделка тоже положительна: наблюдавшегося убытка в этой выборке нет.

Исторические рубли не восстановлены из процентов: стоимость пункта и цены по каждому контракту нужны отдельно. В CSV/XLSX форвард дополнительно содержит среднюю, годовой темп, итог и экстремумы в рублях на один контракт позиции.

'''
for kind,g in a.groupby('Тест',sort=False):text+='## '+kind+'\n\n'+table(g)+'\n\n'
text+='''## Охват и ограничения

Включены все положительные варианты из полной сохранённой сводки рабочих семейств, общего пересчёта Тишины/Заката и свежего нормализованного журнала. Шкальные Засады и Полдень не проходят положительный фильтр. Вечернее какао положительно в наблюдавшемся окне с 21 сентября, но отрицательно во всём журнале: таблица не скрывает эту зависимость от периода.

Ранние выходы какао зависимы; полный выходной день входит в семейство Тишны, его нельзя складывать с основной строкой. Реконструкция отдельно от наблюдавшегося форварда. Все перекрывающиеся циклы также выделены отдельно.

2700 конфигураций перебора и старые исследовательские гипотезы не выданы за независимо протестированные стратегии. Для отдельных положительных утверждений из исходников нет полного ряда сделок, поэтому годовой темп, Шарп и экстремумы для них не придуманы. Полный реестр с этими свидетельствами: ../all_strategies_2026-11-04/strategy_registry.md. Сводная интерпретация: ../final_analysis_2026-11-05/report_ru.md.
'''
(O/'table_ru.md').write_text(text,encoding='utf-8')
try:
 with pd.ExcelWriter(O/'positive_strategies.xlsx',engine='openpyxl') as writer:
  for i,(kind,g) in enumerate(a.groupby('Тест',sort=False),1):
   g.to_excel(writer,sheet_name=f'{i} '+kind[:26],index=False)
  pd.DataFrame({'Методика':text.split('\n\n')[:6]}).to_excel(writer,sheet_name='Методика',index=False)
  for ws in writer.book.worksheets:
   ws.freeze_panes='D2';ws.auto_filter.ref=ws.dimensions
   for col in ws.columns:
    ws.column_dimensions[col[0].column_letter].width=min(55,max(14,len(str(col[0].value))+2))
   for row in ws.iter_rows(min_row=2):
    for cell in row:
     if isinstance(cell.value,float):cell.number_format='0.000'
 print('XLSX written')
except ImportError:print('No openpyxl; CSV and Markdown written')
assert not (a['Средняя на сделку, %']<=0).any()
print(a.groupby('Тест').size().to_string());print(a.iloc[:9,[0,2,5,6,7,8]].to_json(orient='records',force_ascii=True))
