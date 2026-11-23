"""Build README figures from checked-in report CSVs; no network or credentials."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'assets';OUT.mkdir(exist_ok=True)
BG='#0c1424';PANEL='#121e33';TEXT='#e5edf8';MUTED='#9baec8';TEAL='#52dac0';GOLD='#ffcb77';RED='#fa8094'
plt.rcParams.update({'figure.facecolor':BG,'axes.facecolor':PANEL,'savefig.facecolor':BG,'text.color':TEXT,'axes.labelcolor':MUTED,'xtick.color':MUTED,'ytick.color':MUTED,'axes.edgecolor':'#2b3b54','font.family':'DejaVu Sans','font.size':11,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'grid.color':'#33425a','grid.alpha':.35})
def fig(title,subtitle,size=(13,6)):
 f,ax=plt.subplots(figsize=size);f.suptitle(title,x=.08,y=.98,ha='left',fontsize=21,fontweight='bold');f.text(.08,.90,subtitle,color=MUTED,fontsize=10);f.subplots_adjust(top=.82,bottom=.16,left=.08,right=.97);return f,ax
def save(f,name,note):
 f.text(.08,.035,note,color=MUTED,fontsize=9);f.savefig(OUT/name,dpi=160);plt.close(f)
rub=FuncFormatter(lambda x,pos:f'{x/1000:.0f} тыс.')
daily=pd.read_csv(ROOT/'reports/continuation_2026-11-09/two_accounts_daily.csv',parse_dates=['date'])
arch=daily[daily.source=='archive_front'];recent=daily[daily.source!='archive_front']
f,ax=fig('Два модельных счёта · историческая динамика','Начальный капитал: 15 000 ₽ на каждый счёт · один контракт каждого актива · июнь 2025 — сентябрь 2026')
for account,color,label in [('account1',TEAL,'Счёт A'),('account2',GOLD,'Счёт B')]:
 d=arch[arch.account==account].sort_values('date');ax.plot(d.date,d.equity_rub,color=color,lw=2.4,label=f'{label}  ·  {d.equity_rub.iloc[-1]:,.0f} ₽'.replace(',',' '))
ax.axhline(15000,color=MUTED,ls='--',lw=.8);ax.yaxis.set_major_formatter(rub);ax.set_ylabel('Модельная стоимость, ₽');ax.grid(axis='y');ax.legend(facecolor=PANEL,edgecolor='none',labelcolor=TEXT)
save(f,'portfolio-equity.png','Свечной исторический сценарий, не брокерская выписка. FX и исполнение приближённые; новые V2/V3 сюда не входят.')
f,ax=fig('Просадки · цена исторического результата','Отклонение от предыдущего максимума модельной стоимости счёта, ₽')
for account,color,label in [('account1',TEAL,'Счёт A'),('account2',GOLD,'Счёт B')]:
 d=arch[arch.account==account].sort_values('date');dd=d.equity_rub-d.equity_rub.cummax();ax.plot(d.date,dd,color=color,lw=1.8,label=f'{label} · минимум {dd.min():,.0f} ₽'.replace(',',' '));ax.fill_between(d.date,dd,0,color=color,alpha=.10)
ax.yaxis.set_major_formatter(rub);ax.grid(axis='y');ax.legend(facecolor=PANEL,edgecolor='none',labelcolor=TEXT)
save(f,'portfolio-drawdown.png','Просадка по реализованному PnL. Внутридневные потери, изменяющееся ГО и ликвидация позиции могут быть хуже.')
f,ax=fig('Недавний период · отдельный сценарий','21 сентября — 4 ноября 2026 · каждый счёт заново стартует с 15 000 ₽')
for account,color,label in [('account1',TEAL,'Счёт A'),('account2',GOLD,'Счёт B')]:
 d=recent[recent.account==account].sort_values('date');ax.plot(d.date,d.equity_rub,color=color,lw=2.5,label=f'{label} · итог {d.equity_rub.iloc[-1]:,.0f} ₽'.replace(',',' '))
ax.axhline(15000,color=MUTED,ls='--',lw=.8);ax.yaxis.set_major_formatter(rub);ax.grid(axis='y');ax.legend(facecolor=PANEL,edgecolor='none',labelcolor=TEXT)
save(f,'portfolio-recent.png','Реконструированный исторический период, не наблюдённый форвард. Его нельзя механически сшивать с предыдущей кривой.')
monthly=arch.assign(month=arch.date.dt.to_period('M').astype(str)).pivot_table(index='account',columns='month',values='realized_pnl_rub',aggfunc='sum').reindex(['account1','account2'])
f,ax=fig('Помесячный результат · где заработана прибыль','Реализованный модельный PnL, ₽ · крайние месяцы могут быть неполными',(14,4.5))
limit=max(abs(monthly.min().min()),abs(monthly.max().max()));im=ax.imshow(monthly,aspect='auto',cmap='RdYlGn',vmin=-limit,vmax=limit)
ax.set_yticks([0,1],['Счёт A','Счёт B']);ax.set_xticks(range(len(monthly.columns)),monthly.columns,rotation=45,ha='right')
for i in range(2):
 for j in range(len(monthly.columns)):ax.text(j,i,f'{monthly.iloc[i,j]:.0f}',ha='center',va='center',fontsize=8,color='#101923')
f.subplots_adjust(bottom=.29);save(f,'monthly-pnl.png','Источник: two_accounts_daily.csv. Это проверка распределения результата по времени, а не прогноз следующего месяца.')
keys=['coffee_median','coffee_volguard','cocoa_median','cocoa_confirm','cocoa_volguard','cocoa_loweff','cocoa_liquid']
labels=['Медианный якорь · кофе','Барометр · кофе','Медианный якорь · какао','Обратный шаг · какао','Барометр · какао','Шумовой якорь · какао','Объёмный якорь · какао']
metrics=pd.concat([pd.read_csv(ROOT/f'reports/lab_{v}_2026-11-18/metrics.csv') for v in ['v2','v3']])
a=metrics[(metrics.source=='archive')&(metrics.period=='all')].set_index('key').loc[keys]
r=metrics[(metrics.source=='recent')&(metrics.period=='recent')].set_index('key').loc[keys]
f,ax=fig('Семь новых кандидатов · средняя сделка','Длинный архив против периода 21 сентября — 17 ноября 2026 · проценты от номинала',(13,7))
y=np.arange(7);ax.barh(y-.18,a.mean_pct,height=.32,color=TEAL,label='Архив');ax.barh(y+.18,r.mean_pct,height=.32,color=GOLD,label='Недавний период')
ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('Средний результат сделки после модельных издержек, %');ax.grid(axis='x');ax.legend(facecolor=PANEL,edgecolor='none',labelcolor=TEXT);f.subplots_adjust(left=.27)
for i,v in enumerate(r.mean_pct):ax.text(v+.015,i+.2,f'n={int(r.trades.iloc[i])}',va='center',fontsize=9,color=GOLD)
save(f,'candidates.png','Малые выборки: 5–9 недавних сделок. Отбор выполнен после просмотра истории; независимого подтверждения пока нет.')
rob=pd.read_csv(ROOT/'reports/lab_forward_2026-11-18/candidate_robustness.csv');rob=rob[rob.source=='recent'].set_index('key').loc[keys]
f,ax=fig('Устойчивость · что остаётся без лучшей сделки','Сумма результатов недавнего периода, п.п. от номинала; не доходность капитала',(13,7))
ax.barh(y-.22,rob.sum_pct,height=.22,color=TEAL,label='Исходный результат');ax.barh(y,rob.without_best1,height=.22,color=RED,label='Без лучшей сделки');ax.barh(y+.22,rob.extra_cost_025,height=.22,color=GOLD,label='+0,25 п.п. издержек / сделка')
ax.axvline(0,color=TEXT,lw=.8);ax.set_yticks(y,labels);ax.invert_yaxis();ax.grid(axis='x');ax.legend(facecolor=PANEL,edgecolor='none',labelcolor=TEXT,loc='lower right');f.subplots_adjust(left=.27)
save(f,'robustness.png','У шести из семи кандидатов прибыль исчезает без одной лучшей сделки. Это основание для виртуального наблюдения, не денег.')
coverage=pd.read_csv(ROOT/'reports/status_2026-11-18/observation_days.csv');coverage['date']=pd.to_datetime(coverage.file.str.extract(r'(\d{4}-\d{2}-\d{2})')[0]);z=coverage.set_index('date').rows.reindex(pd.date_range('2026-11-05','2026-11-18'),fill_value=0)
f,ax=fig('Покрытие наблюдений · перерыв виден в данных','Количество сохранённых снимков всех трёх активов за день · срез 18 ноября около 14:01 МСК')
ax.bar(z.index,z.values,color=[TEAL if v else RED for v in z.values]);ax.axvspan(pd.Timestamp('2026-11-11 12:19'),pd.Timestamp('2026-11-18 13:58'),color=RED,alpha=.12);ax.set_xticks(z.index,z.index.strftime('%d.%m'),rotation=45);ax.set_ylabel('Снимков');ax.grid(axis='y')
save(f,'coverage.png','11–18 ноября: около 7 дней без наблюдений. 5, 11 и 18 ноября — неполные дни; реконструкция свечами не заполняет этот график.')
hero='''<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="360" viewBox="0 0 1400 360"><defs><linearGradient id="g"><stop stop-color="#0c1424"/><stop offset="1" stop-color="#17344a"/></linearGradient></defs><rect width="1400" height="360" rx="20" fill="url(#g)"/><path d="M800 300L865 256 920 275 970 200 1040 222 1110 130 1165 157 1230 88 1370 48" stroke="#52dac0" stroke-width="4" fill="none" opacity=".55"/><text x="70" y="85" fill="#52dac0" font-size="19" font-family="Arial" letter-spacing="5">MOEX · QUANTITATIVE RESEARCH</text><text x="65" y="171" fill="#e5edf8" font-size="67" font-family="Arial" font-weight="bold">COCOA / COFFEE / ORANGE</text><text x="70" y="224" fill="#a5bad2" font-size="25" font-family="Arial">Гипотеза → данные → проверка → наблюдение</text><text x="70" y="300" fill="#ffcb77" font-size="19" font-family="Arial">Исследовательская платформа · российский срочный рынок</text></svg>'''
(OUT/'hero.svg').write_text(hero,encoding='utf8')
manifest={'portfolio':'reports/continuation_2026-11-09/two_accounts_daily.csv','candidates':['reports/lab_v2_2026-11-18/metrics.csv','reports/lab_v3_2026-11-18/metrics.csv'],'robustness':'reports/lab_forward_2026-11-18/candidate_robustness.csv','coverage':'reports/status_2026-11-18/observation_days.csv','note':'Hero path is decorative. All PNG charts use the referenced numeric data.'}
import json
(OUT/'sources.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
print('Built 7 charts and hero banner from report CSVs.')
