from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'reports/selected_overview_2026-11-05';O.mkdir(exist_ok=True)
F=ROOT/'reports/final_analysis_2026-11-05';A=ROOT/'reports/asset_selection_2026-11-05';B=ROOT/'reports/bootstrap_2026-11-05'
models=[dict(id='A1_coffee',account=1,name='Рассвет гибрид',asset='COFFEE',label='Кофе',raw='РАССВЕТ ГИБРИД',kind='dawn'),dict(id='A1_cocoa',account=1,name='Рассвет рано до ICE',asset='COCOA',label='Какао',raw='РАССВЕТ РАНО ДО ICE',kind='dawn'),dict(id='A1_orange',account=1,name='Тишина 1.5%',asset='ORANGE',label='Сок',raw='ТИШИНА 1.5',kind='quiet'),dict(id='A2_coffee',account=2,name='Рассвет с вечера',asset='COFFEE',label='Кофе',raw='РАССВЕТ С ВЕЧЕРА',kind='dawn'),dict(id='A2_cocoa',account=2,name='Рассвет до ICE',asset='COCOA',label='Какао',raw='РАССВЕТ ДО ICE',kind='dawn'),dict(id='A2_orange',account=2,name='ORB ICE 30 минут',asset='ORANGE',label='Сок',raw='ORB 30',kind='orb')]
h=pd.read_csv(ROOT/'data/backtest_all/daily.csv',index_col=0);hs=pd.read_csv(ROOT/'data/backtest_all/summary.csv');ps=pd.read_csv(ROOT/'reports/positive_strategies_2026-11-05/positive_strategies.csv');ps=ps[ps.iloc[:,2]=='Бэктест'];fw=pd.read_csv(F/'summary.csv');pb=pd.read_csv(B/'pnl_bootstrap.csv');pn=pd.read_csv(B/'null_tests.csv');px=pd.read_csv(B/'price_bootstrap.csv');op=pd.read_csv(A/'price_finalists/price_bootstrap.csv');ob=pd.read_csv(A/'orange_bootstrap.csv');on=pd.read_csv(A/'orange_search_null_tests.csv');os=pd.read_csv(A/'orange_results.csv');ss=pd.read_csv(A/'strict_comparisons.csv');od=pd.read_csv(A/'orange_offset_depth.csv')
records=[];hist=[];daily={};forward=[];prices=[];boot=[];null=[];breaks=[]
def collect(m,section,df):
 if not len(df):return
 q=df.copy();q.insert(0,'model_id',m['id']);q.insert(1,'model',m['name']);q.insert(2,'account',m['account']);q.insert(3,'selected_asset',m['asset']);records.append((section,q))
def basic(tr,idx):
 tr=tr.copy();tr.index=pd.to_datetime(tr.index);d=tr.groupby(level=0).sum().reindex(idx,fill_value=0);eq=np.r_[0,d.cumsum()];neg=-tr[tr<0].sum();pos=tr[tr>0].sum()
 return dict(trades=len(tr),mean_pct=tr.mean(),median_pct=tr.median(),sum_pct=tr.sum(),annual_pct=tr.sum()*365/len(idx),sharpe=d.mean()/d.std()*np.sqrt(365),profit_factor=pos/neg if neg else np.nan,win_pct=tr.gt(0).mean()*100,avg_win_pct=tr[tr>0].mean(),avg_loss_pct=tr[tr<0].mean(),worst_pct=tr.min(),best_pct=tr.max(),dd_pct=(eq-np.maximum.accumulate(eq)).min(),without_best_sum_pct=tr.sum()-tr.max(),without_best5_sum_pct=tr.sum()-tr.nlargest(5).sum(),calendar_days=len(idx),from_date=str(idx.min().date()),to_date=str(idx.max().date()),trades_per_year=len(tr)*365/len(idx))
for m in models:
 if m['kind']=='dawn':
  col=m['raw']+' / '+('кофе' if m['asset']=='COFFEE' else 'какао');v=h[col].dropna();tr=pd.Series(v[v!=0].values,index=pd.to_datetime(v[v!=0].index));idx=pd.date_range(v.index.min(),v.index.max());r=basic(tr,idx);old=hs[hs['модель']==col].iloc[0]
  r.update(t_trade=old['t_сделок'],t_day=old['t_дней'],old_sharpe_sqrt252=old.sharpe,first_half_sum_pct=old['1я_пол_%'],second_half_sum_pct=old['2я_пол_%'])
  assert len(tr)==old['сделок'] and abs(tr.sum()-old['итог_%'])<1e-8
  f=fw[(fw.strategy==m['raw'])&(fw.asset==m['asset'])];collect(m,'forward',f)
  b=pb[(pb.strategy==m['raw'])&(pb.asset==m['asset'])];collect(m,'pnl_bootstrap',b)
  n=pn[(pn.strategy==m['raw'])&(pn.asset==m['asset'])];collect(m,'null_tests',n)
  p=px[(px.strategy==m['raw'])&(px.asset==m['asset'])];collect(m,'price_scenarios',p)
  collect(m,'archived_backtest',pd.DataFrame([old.to_dict()]))
 else:
  key='quiet_off1.5' if m['kind']=='quiet' else 'orb_strict_30_False';path=A/'trades'/(key+'.csv' if m['kind']=='quiet' else 'ORANGE_'+key+'.csv');t=pd.read_csv(path);tr=pd.Series(t.net.values,index=pd.to_datetime(t.date));idx=pd.date_range('2025-06-10','2026-09-20');r=basic(tr,idx)
  q=os[os.key==key] if m['kind']=='quiet' else ss[(ss.key==key)&ss.asset.eq('ORANGE')];collect(m,'time_splits',q)
  n=on[on.key==key];collect(m,'null_tests',n)
  p=op[op.strategy==m['raw']];collect(m,'price_scenarios',p)
  if m['kind']=='quiet':
   collect(m,'pnl_bootstrap',ob[ob.key==key]);collect(m,'depth_stress',od[(od.family=='quiet')&(od.off==1.5)])
 daily[m['id']]=tr.groupby(level=0).sum().reindex(idx,fill_value=0)
 hist.append(dict(model_id=m['id'],account=m['account'],name=m['name'],asset=m['label'],**r))
 collect(m,'historical',pd.DataFrame([r]))
H=pd.DataFrame(hist);H.to_csv(O/'historical.csv',index=False,encoding='utf-8-sig')
for section in sorted({s for s,q in records}):
 q=pd.concat([q for s,q in records if s==section],ignore_index=True);q.to_csv(O/f'{section}.csv',index=False,encoding='utf-8-sig')
long=[]
for section,q in records:
 idcols=['model_id','model','account','selected_asset'];other=[c for c in q if c not in idcols]
 for _,r in q.iterrows():
  qualifiers={k:str(r[k]) for k in ['period','source','mode','selection','scenario','block','extra_cost_pct','depth'] if k in q and pd.notna(r[k])}
  for c in other:
   if pd.notna(r[c]):long.append(dict(model_id=r.model_id,model=r.model,account=r.account,asset=r.selected_asset,section=section,case=json.dumps(qualifiers,ensure_ascii=False),metric=c,value=r[c]))
pd.DataFrame(long).to_csv(O/'all_metrics_long.csv',index=False,encoding='utf-8-sig')
# Shared historical descriptive correlations; this is not a joint synthetic portfolio test.
shared=pd.date_range('2025-06-20','2026-09-17');D=pd.DataFrame({m['id']:daily[m['id']].reindex(shared,fill_value=0) for m in models});corr=D.corr();corr.to_csv(O/'correlations.csv',encoding='utf-8-sig')
monthly=pd.concat([v.resample('ME').sum().rename(k) for k,v in daily.items()],axis=1);monthly.to_csv(O/'monthly.csv',encoding='utf-8-sig')
fig,axes=plt.subplots(2,1,figsize=(13,9))
for ax,account in zip(axes,[1,2]):
 for m in models:
  if m['account']==account:
   d=daily[m['id']];ax.plot(d.index,d.cumsum(),label=m['name']+' / '+m['label'])
 ax.set_title(f'Счёт {account}: исторические модельные результаты по отдельности');ax.set_ylabel('Сумма доходностей, п.п. номинала');ax.legend();ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(O/'historical_curves.png',dpi=150);plt.close(fig)
P=pd.read_csv(O/'price_scenarios.csv');labels={'block5':'Блок 5','block20':'Блок 20','low_vol':'Вола ×0.6','high_vol':'Вола ×1.8','trend_up':'Рост','trend_down':'Падение','jump_stress':'Скачки','execution_stress':'Исполнение','no_edge_signs':'Случайные знаки','switching_vol':'Смена волы'}
v=P.pivot(index='model_id',columns='scenario',values='p_loss').reindex(index=[m['id'] for m in models],columns=labels)*100
fig,ax=plt.subplots(figsize=(14,6));im=ax.imshow(v.to_numpy(),cmap='RdYlGn_r',vmin=0,vmax=100,aspect='auto');ax.set_xticks(range(10),list(labels.values()),rotation=35,ha='right');ax.set_yticks(range(6),[f"{m['account']}: {m['name']} / {m['label']}" for m in models])
for i in range(6):
 for j in range(10):ax.text(j,i,f'{v.iloc[i,j]:.0f}%',ha='center',va='center')
ax.set_title('Доля убыточных годовых путей — условные модели, по 100 путей на режим');fig.colorbar(im,ax=ax,label='%');fig.tight_layout();fig.savefig(O/'selected_regimes.png',dpi=150);plt.close(fig)
def table(df):
 x=df.copy()
 for c in x:
  if pd.api.types.is_float_dtype(x[c]):x[c]=x[c].map(lambda z:'—' if pd.isna(z) else f'{z:.3f}')
 return '| '+' | '.join(map(str,x.columns))+' |\n|'+'|'.join(['---']*len(x.columns))+'|\n'+'\n'.join('| '+' | '.join(str(z).replace('|','/') for z in row)+' |' for row in x.itertuples(index=False,name=None))
ren={'account':'Счёт','name':'Стратегия','asset':'Актив','trades':'Сделок','mean_pct':'Средняя %','median_pct':'Медиана %','annual_pct':'Годовой темп %','sum_pct':'Сумма п.п.','sharpe':'Шарп','profit_factor':'PF','win_pct':'Побед %','worst_pct':'Худшая %','best_pct':'Лучшая %','dd_pct':'Просадка п.п.','avg_win_pct':'Средняя победа %','avg_loss_pct':'Средний убыток %','without_best_sum_pct':'Без лучшей, п.п.','without_best5_sum_pct':'Без лучших 5, п.п.'}
parts=['''# Полный обзор шести выбранных стратегий

Срез тестов: закрытые даты до 04.11.2026. Новые исторические сравнения сока заканчиваются 20.09.2026; котировки/ГО для размера позиции — отдельный снимок 05.11.2026 15:38 МСК. Рабочая торговля не включалась. Ниже сведены все ранее рассчитанные показатели именно выбранных версий; отсутствующие проверки помечены явно.

## Состав и правила

| Счёт | Стратегия | Актив | Вход / сигнал | Выход |
|---|---|---|---|---|
| 1 | Рассвет гибрид | Кофе | 11:00 МСК; среднее утреннего и вечернего z, вход против отклонения при |z|>0.75 | Конец сессии, модель около 23:44–23:45 |
| 1 | Рассвет рано до ICE | Какао | 10:30; утренний z, |z|>0.75 | К закрытию ICE |
| 1 | Тишина 1.5% | Сок | Утро с 09:00; две лимитки ±1.5%, ожидание 60 минут, одна активная пара | Возврат к опорной цене либо перед открытием ICE |
| 2 | Рассвет с вечера | Кофе | 11:00; дрейф от предыдущего закрытия ICE, |z|>0.75 | Конец сессии |
| 2 | Рассвет до ICE | Какао | 11:00; утренний z, |z|>0.75 | К закрытию ICE |
| 2 | ORB ICE 30 минут | Сок | Пробой диапазона первых 30 минут после открытия ICE, одна сделка в день | 23:44 МСК; выбранный вариант без фиксированного стопа |

Нормировка «Рассветов» использует до 60 прошлых доступных наблюдений, минимум 20. У названия «Рассвет до ICE» в проверенном коде выход привязан к **закрытию** ICE. У «Тишины» граница — **открытие** ICE. Эти окна нельзя смешивать.

Часы ICE переводятся по конкретной дате; у сока собственное окно 08:00–14:00 Нью-Йорк. Новый ORB исполняет скачок через уровень по доступной худшей цене плюс тик, а не по уже пройденному уровню. При неясном порядке одновременного пробоя двух границ сделка пропускается. У пассивной ветки запрещён налив в минуту без бара и взятие цели в минуту входа.

## Как читать единицы

Средние и экстремумы — проценты **номинала отдельной позиции**, не депозита. Сумма и просадка — арифметические процентные пункты; они не являются сложной доходностью счёта. Годовой темп — сумма процентов ×365 / длина календарного окна, не CAGR и не прогноз. Шарп в общей таблице пересчитан по календарным дневным результатам с нулевыми днями, ×√365, безрисковая ставка 0. Прежний архивный Sharpe с √252 сохранён отдельным полем.

PF = сумма положительных результатов / модуль суммы отрицательных. Все результаты после соответствующей модели издержек, однако реальная очередь и брокерское исполнение не измерены. В историческом форварде рубли нормированы на один контракт каждой принятой позиции. Годовые доходности разных строк нельзя складывать как доходность одного портфеля.

## Историческая доходность и качество сделок
''']
parts.append(table(H[['account','name','asset','trades','mean_pct','median_pct','annual_pct','sum_pct','sharpe','profit_factor','win_pct']].rename(columns=ren)))
parts.append('''
Это разные по длине исходные истории. Даты, длительность и частота сделок:
''');parts.append(table(H[['account','name','from_date','to_date','calendar_days','trades_per_year']]))
parts.append('''
Исторические «Рассветы» описывают прежние исследовательские правила и старый выбор front-контрактов. После исправлений 4 ноября версия исполнения изменилась. Соковые варианты 1.5% и ORB30 выбраны в новом сравнении по уже известной истории. Эти результаты не объявлены независимой проверкой новых правил на ещё не виденных данных.

### Риск, экстремумы и концентрация прибыли
''');parts.append(table(H[['account','name','dd_pct','worst_pct','best_pct','avg_win_pct','avg_loss_pct','without_best_sum_pct','without_best5_sum_pct']].rename(columns=ren)))
parts.append('''
Худшая сделка отличается от просадки: просадку может образовать серия сделок, а внутридневное движение против позиции может быть глубже дневной кривой. Показатели «без лучшей» и «без лучших пяти» — описательная чувствительность результата к удачным событиям, не новая торговая стратегия.

![Исторические кривые](historical_curves.png)

### Временная устойчивость

Для «Рассветов» сохранены суммы двух половин исторической серии, t-статистики сделок и дней. Для сока — временное разделение до 2026 и в 2026. Половины и годы — разные способы разбивки, не сопоставимые по длине независимые TEST.
''');parts.append(table(H[H.asset!='Сок'][['name','t_trade','t_day','first_half_sum_pct','second_half_sum_pct','old_sharpe_sqrt252']]))
T=pd.read_csv(O/'time_splits.csv');parts.append(table(T[['model','period','trades','mean_pct','annual_pct','sharpe','dd_pct','worst_pct','best_pct']]))
parts.append('''
Полные месячные суммы всех шести вариантов находятся в monthly.csv. Период 2026 по соковым стратегиям ранее уже рассматривался при других исследованиях: он не назван нетронутой новой выборкой.

## Наблюдавшийся форвард

Только строки shadow 21.09–04.11.2026, последовательные позиции, без reconstructed. Для кофе/какао это отдельное окно после конца исторических кэшей. У двух выбранных соковых версий собственного форварда **нет**; прежние циклы «Тишины» с отступом 1% не подставлены вместо версии 1.5%.
''')
FF=pd.read_csv(O/'forward.csv');q=FF[(FF.period=='independent')&FF['mode'].eq('shadow')&FF.selection.eq('sequential')]
parts.append(table(q[['account','model','trades','mean_pct','net_rub1','win_pct','profit_factor','dd_rub1','worst_rub1','best_rub1','ci_low','ci_high','net_without_best']]))
parts.append('''
ci_low/ci_high — прежние 95% дневные bootstrap-интервалы средней на сделку, сохраняющие внутри дня зависимые сделки. У этих выбранных форвардных «Рассветов» интервалы включают ноль. Положительный итог пока не даёт уверенного отделения среднего от нуля.

### Последний отрезок форварда, 15.10–04.11
''');q=FF[(FF.period=='recent')&FF['mode'].eq('shadow')&FF.selection.eq('sequential')];parts.append(table(q[['account','model','trades','mean_pct','net_rub1','dd_rub1','worst_rub1','best_rub1']]))
parts.append('''
Раннее какао на последнем отрезке отрицательно, несмотря на положительный общий форвард. Кофейные варианты положительны в этом коротком окне. Это различие режимов, которое нельзя скрывать одним общим средним.

### Весь серверный журнал, включая реконструкцию

Этот раздел показывает накопленную запись, а не независимый форвард: в нём есть восстановленные строки и даты, пересекающиеся с историческим исследованием.
''');q=FF[(FF.period=='all')&FF['mode'].eq('all')&FF.selection.eq('sequential')];parts.append(table(q[['account','model','trades','mean_pct','net_rub1','win_pct','profit_factor','dd_rub1','worst_rub1','best_rub1']]))
parts.append('''
В forward.csv сохранены **все** имевшиеся разрезы: полный период, октябрь, последний отрезок, наблюдения/реконструкция, последовательный и полный учёт. Отдельные интервалы нельзя складывать: они пересекаются.

## Дневной PnL-бутстрап

Для исторических и форвардных «Рассветов»: 5 000 путей на сценарий, горизонт 365 календарных дней; IID дней, stationary блоки 5/20, последняя половина истории, дополнительные издержки 0.10/0.25 п.п. на сделку. Для «Тишины» 1.5%: 5 000 путей, блоки 5/20 и дополнительные издержки 0.10 п.п. Для **строгого ORB30 отдельного такого PnL-прогона нет**: его исходные нулевые тесты и полноценные ценовые прогоны приведены ниже. Bootstrap прежнего более оптимистичного ORB не подменяет строгую версию.

В таблице — исторический блок 5 без дополнительных затрат. Доля убытков условна относительно сохранённого исторического PnL; это не рыночный прогноз.
''')
PB=pd.read_csv(O/'pnl_bootstrap.csv');q=PB[((PB.source=='history')&PB.scenario.eq('stationary_5'))|((PB.model_id=='A1_orange')&PB.block.eq(5)&PB.extra_cost_pct.eq(0))].copy();q['loss_pct']=q.p_loss*100
parts.append(table(q[['account','model','loss_pct','total_p05','total_p50','total_p95','dd_p05']]))
parts.append('''
Все оставшиеся исторические сценарии, форвардные пути, квантили средней сделки, Sharpe, числа сделок и пути без сделок — в pnl_bootstrap.csv без потери исходных полей. Различие между PnL-бутстрапом и ценовым replay принципиально: первый повторяет уже полученные результаты; второй заново рассчитывает решения стратегии на новом пути цены.

## Ценовые режимы: полный replay правил

Для каждой выбранной стратегии выполнены десять режимов, по 100 годовых путей после 70 дней прогрева. Варианты одного актива разделяют пути; совместная синтетическая корреляция кофе/какао/сока не калибровалась. Синтетический базовый путь сохраняет целые донорские дни, а не перемешивает отдельные сделки.

Режимы: блок 5/20; волатильность ×0.6/×1.8; дополнительный дневной тренд ±0.15%; скачки ±3% с вероятностью 8% дня при воле ×1.4; смена низкой/высокой волы; случайные знаки минутных изменений; стресс исполнения. В пассивном стрессе проход 5 тиков вместо 2, всем стратегиям добавлены затраты 0.10 п.п. на сделку. У ORB вход уже моделируется с тиком и скачком через порог; лимитный проход 5 тиков к нему не применяется.

### Базовая ценовая модель
''')
q=P[P.scenario=='block5'].copy();q['loss_pct']=q.p_loss*100
parts.append(table(q[['account','model','loss_pct','mean_trade_p05','mean_trade_p50','mean_trade_p95','total_p05','total_p50','total_p95','dd_p05','dd_p50','sharpe_p50','n_trades_p50','worst_trade','best_trade']]))
parts.append('''
P05/P95 — квантили условного распределения путей; это 90%-й центральный диапазон, не доверительные границы будущего рынка. worst_trade/best_trade — экстремумы среди всех сделок всех 100 путей данного режима, не средние и не исторические экстремумы. Дневная просадка может недооценивать внутридневное движение.

### Все режимы: доля убыточных лет

![Убыточные пути](selected_regimes.png)

### Исполнительский стресс
''');q=P[P.scenario=='execution_stress'].copy();q['loss_pct']=q.p_loss*100;parts.append(table(q[['account','model','loss_pct','mean_trade_p50','total_p05','total_p50','total_p95','dd_p05','sharpe_p50','n_trades_p50']]))
parts.append('''
По этой модели кофейные стратегии лучше переносят дополнительные издержки. У «Тишины» 1.5% медиана становится близка к нулю, около 48% путей убыточны. ORB30 сохраняет положительную медиану, но значительные просадки остаются.

### Высокая волатильность и хвост риска
''');q=P[P.scenario=='high_vol'].copy();q['loss_pct']=q.p_loss*100;parts.append(table(q[['account','model','loss_pct','total_p05','total_p50','total_p95','dd_p05','worst_trade','best_trade']]))
parts.append('''
Особенно важно: у сокового ORB P05 дневной арифметической просадки около −173 п.п. в высокой волатильности при положительной годовой медиане. Это не −173% депозита, но показывает, что высокий годовой темп не определяет допустимый размер позиции. Без ограничения размера и понятного денежного лимита модельный плюс не защищает счёт.

В price_scenarios.csv сохранены **все поля всех 60 комбинаций** стратегия/режим: три квантили годового результата и средней сделки, Sharpe, обе просадки, число сделок, доля путей без сделок и экстремумы. На 100 повторах шаг доли 1 п.п.; при доле 50% стандартная ошибка Монте-Карло около 5 п.п. Ноль из ста не означает нулевого риска.

### Глубина исполнения «Тишины» 1.5% на самой истории
''');dep=pd.read_csv(O/'depth_stress.csv');parts.append(table(dep[dep.period=='all'][['depth','trades','mean_pct','mean_extra_010','sum_pct']]))
parts.append('''
mean_extra_010 — та же средняя после дополнительных 0.10 п.п. на сделку. При 10 тиках запас исчезает. Для остальных пяти выбранных стратегий отдельная аналогичная сетка лимитного прохода не выполнялась или неприменима; они не получили заимствованных цифр от «Тишины».

## Статистические проверки и множественный отбор

Нулевая гипотеза — средний дневной net-PnL не положителен; центрированный stationary bootstrap, длина исходной выборки. У прежних «Рассветов» p_holm_selected_family учитывает выбранные 15 исторических либо семь положительных форвардных потоков. У новых соковых кандидатов p_holm_new_search учитывает 106 новых сравнений. Эти поправки имеют **разные семейства**, их нельзя сравнивать как один общий рейтинг p.
''')
NN=pd.read_csv(O/'null_tests.csv');parts.append(table(NN[[c for c in ['account','model','source','block','p_raw','p_holm_selected_family','p_holm_new_search','sample_days','sample_trades'] if c in NN]]))
parts.append('''
У коротких наблюдавшихся форвардных «Рассветов» поправленные p не проходят 5%. У «Тишины» 1.5% в новом наборе около 0.021, у ORB30 — около 0.187/0.083: выбранный ORB не проходит 5% после поправки по новому поиску. Это ограничение силы вывода, даже при привлекательном среднем.

Полный DSR/PBO/Reality Check всего старого поиска не рассчитан: нет полной временной матрицы всех прежних конфигураций и точного полного числа испытаний. Число 2700 итоговых строк сетки не заменяет нужные ряды. Дополнительные синтетические повторения не создают новой независимой рыночной истории.

## Связь стратегий между собой

Историческая корреляция дневных процентов на общей календарной сетке 20.06.2025–17.09.2026:
''');parts.append(table(corr.rename(index={m['id']:m['name']+' / '+m['label'] for m in models},columns={m['id']:m['name']+' / '+m['label'] for m in models}).reset_index()))
parts.append('''
Две кофейные версии имеют корреляцию около 0.80 на более длинном собственном общем окне; две какаовые — около 0.72. В выбранном общем окне всех шести числа могут отличаться. У соковой пары на всей её истории около −0.029. Разные счета разделяют учёт, но не устраняют общий рыночный риск. Совокупный портфель из шести с заданным капиталом и реалистичным совместным исполнением отдельно не бэктестировался.

## Размер позиции при 15 000 ₽ на счёт

Снимок Финама 05.11.2026 15:38 МСК для текущего доступного счёта, по 5 000 ₽ на актив. Для двух новых счетов требования могут отличаться. ГО меняется, это не актуальная проверка на момент будущего запуска.

| Актив | Покупка / продажа: максимум контрактов | Одинаковый максимум для обеих сторон | Максимальное ГО при этом количестве | Остаток бюджета актива |
|---|---|---|---|---|
| Кофе KCX6 | 11 / 10 | 10 | 4 589.39 ₽ | 410.61 ₽ |
| Какао CCX6 | 4 / 3 | 3 | 3 759.99 ₽ | 1 240.01 ₽ |
| Сок OJF7 | 1 / 1 | 1 | 3 367.90 ₽ | 1 632.10 ₽ |

Это технические пределы, не выбранный безопасный размер и не рекомендация открыть максимум. ГО — залог; плечо возникает из отношения полного номинала к этому залогу. После деления бюджета на ГО дополнительно умножать количество на плечо нельзя. Комиссии, вариационная маржа и возможное повышение ГО требуют запаса.

Равные 5 000 ₽ на актив не означают равный риск: номинал контракта, волатильность и хвост убытка различаются. Исторические худшие проценты не переведены автоматически в убыток именно депозита 15 000 ₽: для этого нужны цены/валютная стоимость пункта, позиция и денежный путь в каждой дате.

## Вывод по каждой стратегии

- **Гибрид кофе:** сильная история, положительный короткий форвард и хорошая устойчивость в заданных стрессах. Основные ограничения — отбор на прежней истории, малое число наблюдавшихся сделок и зависимость от другой кофейной версии.
- **Вечерний кофе:** высокий исторический результат при более умеренном худшем убытке, положительный форвард. Значительно пересекается с гибридом по рыночному риску; отдельным независимым источником доходности автоматически не считается.
- **Раннее какао до ICE:** сильная средняя и положительный общий форвард. Историческая просадка глубже обычного входа, последний форвардный отрезок отрицателен.
- **Обычное какао до ICE:** более умеренный исторический риск при меньшем эффекте; наблюдавшийся плюс слабее раннего варианта. Не является максимальным Sharpe среди всех какаовых исследований; выбран как компромисс доходности и имеющихся наблюдений.
- **Тишина сок 1.5%:** лучше прежнего отступа 1%, положительна в обеих частях истории. Основная проблема — исполнение: 48% убыточных ценовых путей в стрессе и исчезновение преимущества при сочетании 10 тиков и дополнительных затрат. Собственного форварда этой версии нет.
- **ORB сок 30:** сильный исторический результат и положительные обе части, отдельный механизм с низкой прежней корреляцией к утреннему возврату. Самый важный риск — глубокая просадка в волатильных путях, отсутствие фиксированного стопа, отсутствие собственного форварда и непрохождение поправки нового поиска на 5%.

Ни одна версия не получила статуса «доказанная прибыль на реальных деньгах». Новые соковые настройки пока являются исследовательским выбором. Рабочие правила и разрешения брокера при подготовке этого обзора не менялись.

## Где лежат все показатели

- **all_metrics_long.csv** — полный перечень значений всех выбранных строк источников, с названием стратегии, разделом и условиями сценария; исходные поля не отброшены ради коротких таблиц.
- historical.csv — сводная история, PF, средние победы/убытки, экстремумы, концентрация, даты и частота.
- archived_backtest.csv — первоначальные t-статистики, половины и старый Sharpe «Рассветов».
- forward.csv — все периоды и варианты источника форварда.
- time_splits.csv — исторические части выбранных соковых версий.
- pnl_bootstrap.csv / price_scenarios.csv / null_tests.csv / depth_stress.csv — все сохранённые сценарные и статистические показатели.
- monthly.csv / correlations.csv — временные разрезы и совместная историческая динамика.
- table.html — удобные полные таблицы и графики.
- coverage.csv — наличие и отсутствие проверок для каждой выбранной версии.
- manifest.csv — источники и SHA256.
''')
# Escape literal |z| in the rules table without changing numerical content.
report='\n\n'.join(parts).replace('|z|>0.75','abs(z)>0.75')
(O/'report_ru.md').write_text(report,encoding='utf8')
coverage=[]
for m in models:coverage.append(dict(model=m['name'],asset=m['label'],historical=True,observed_forward=m['kind']=='dawn',pnl_bootstrap=m['kind']!='orb',price_replay_10_regimes=True,null_test=True,limit_depth_grid=m['kind']=='quiet',new_rules_certified=False))
pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False,encoding='utf-8-sig')
htmltext='<meta charset="utf-8"><title>Шесть выбранных стратегий — полный обзор</title><style>body{font:14px system-ui;margin:25px}section{overflow:auto;max-height:70vh}table{border-collapse:collapse}th,td{border:1px solid #ccd;padding:7px;white-space:nowrap}th{position:sticky;top:0;background:#edf2f6}img{max-width:100%}</style><h1>Шесть выбранных стратегий</h1><p>Срез тестов до 04.11.2026. Проценты от номинала, не депозита. Новые соковые версии без собственного форварда. Полный текст и ограничения — report_ru.md.</p><img src="historical_curves.png"><img src="selected_regimes.png">'
for name in ['historical','coverage','time_splits','forward','pnl_bootstrap','price_scenarios','null_tests','depth_stress']:
 df=pd.read_csv(O/f'{name}.csv');htmltext+='<h2>'+name+'</h2><section>'+df.to_html(index=False,float_format=lambda z:f'{z:.3f}',na_rep='—')+'</section>'
(O/'table.html').write_text(htmltext,encoding='utf8')
assert len(H)==6 and len(P)==60 and not H[['mean_pct','annual_pct','sharpe','profit_factor']].isna().any().any()
assert len(q:=FF[(FF.period=='independent')&FF['mode'].eq('shadow')&FF.selection.eq('sequential')])==4
manifest=[]
for base in [O,F,A,B]:
 for f in base.glob('*.csv'):
  if f.name!='manifest.csv':manifest.append(dict(file=str(f.relative_to(ROOT)),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
pd.DataFrame(manifest).to_csv(O/'manifest.csv',index=False)
print('Validated: six strategies, four independent observed forward series, 60 price scenarios;',len(long),'source metric values aggregated')
print(H[['account','name','asset','trades','mean_pct','annual_pct','sharpe','profit_factor','win_pct','dd_pct']].to_json(orient='records',force_ascii=True))
