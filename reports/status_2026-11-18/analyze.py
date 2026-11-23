"""Read-only analysis of the downloaded server records; no strategy execution."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.research_variants import RULES
from src.dawn_variants import VARIANTS
from src.specs import SPECS
OUT=Path(__file__).resolve().parent
RAW=OUT/'raw'
state=json.loads((RAW/'state.json').read_text(encoding='utf-8-sig'))
audit=json.loads((RAW/'observation_audit.json').read_text(encoding='utf-8-sig'))
events=pd.read_json(RAW/'events.jsonl',lines=True,convert_dates=False)
events['at']=pd.to_datetime(events.known_at,utc=True)
exits=events[events.kind.eq('paper_exit')].copy()
exits['interrupted']=False
for gap in audit['gaps']:
    exits['interrupted'] |= (pd.to_datetime(exits.entry_at,utc=True)<pd.Timestamp(gap['from'])) & (exits['at']>=pd.Timestamp(gap['to']))
exits.to_csv(OUT/'closed_trades.csv',index=False,encoding='utf-8-sig')
rows=[]
for r in RULES:
    ev=events[events.key.eq(r.key)]
    allx=exits[exits.key.eq(r.key)]
    x=allx[~allx.interrupted]
    st=state['rules'].get(r.key,{})
    rows.append(dict(key=r.key,name=r.name,asset=r.asset,closed=len(x),sum_pct=x.net_pct.sum() if len(x) else None,mean_pct=x.net_pct.mean() if len(x) else None,wins=int((x.net_pct>0).sum()),worst_pct=x.net_pct.min() if len(x) else None,best_pct=x.net_pct.max() if len(x) else None,interrupted_closed=int(allx.interrupted.sum()),raw_sum_pct=allx.net_pct.sum() if len(allx) else None,open=bool(st.get('position')),pairs=int(ev.kind.eq('paper_pair').sum()),last_state_date=st.get('date'),last_skip=st.get('skip_reason')))
summary=pd.DataFrame(rows)
summary.to_csv(OUT/'strategy_summary.csv',index=False,encoding='utf-8-sig')
oldcut=pd.Timestamp('2026-11-09T14:22:50.391521Z')
recent=exits[exits['at']>oldcut]
recent.to_csv(OUT/'since_previous_report.csv',index=False,encoding='utf-8-sig')

# Legacy records are a separate engine. Report stored PnL only where present;
# never count reconstructed fills as observed or overlapping cycles as a portfolio.
names={f"dawn{v['sfx']}_journal.csv":v['name'] for v in VARIANTS.values()}
names.update({'dusk_journal.csv':'Закат','dusk_morning_journal.csv':'Тишина','noon_journal.csv':'Полдень','ambush_journal.csv':'Засада','ambush_dawn_journal.csv':'Засада на рассвете','ambush_scale_journal.csv':'Засада по шкале','ambush_scale_late_journal.csv':'Засада по шкале 11:45','ambush_filter_journal.csv':'Засада с фильтром'})
legacy=[];unresolved=[]
for fname,name in names.items():
    d=pd.read_csv(RAW/fname)
    daycol='date' if 'date' in d else 'day'
    if 'asset' not in d:d['asset']='COCOA'
    for asset,g in d.groupby('asset'):
        g=g[g[daycol].astype(str)>='2026-11-05'].copy()
        if g.empty:continue
        amb=fname.startswith('ambush')
        entry='fill_cross_at' if amb else ('price_entry' if fname.startswith('dawn') else ('entry_price' if fname.startswith('noon') else 'fill_price'))
        exitcol='exit_px_cross' if amb else ('price_exit' if fname.startswith('dawn') else 'exit_price')
        opened=g.side.ne(0)&g[entry].notna()
        closed=opened&g[exitcol].notna()
        bad=pd.Series(False,index=g.index)
        for c in ['note','status']:
            if c in g:bad |= g[c].fillna('').str.contains('восстанов|прерван|backfill|reconstruct',case=False,regex=True)
        mode=g['mode'].fillna('unknown') if 'mode' in g else pd.Series('legacy_dawn',index=g.index)
        legacy.append(dict(file=fname,name=name,asset=asset,from_day=g[daycol].min(),through_day=g[daycol].max(),rows=len(g),closed_records=int(closed.sum()),unresolved=int((opened&~closed).sum()),flagged_rows=int(bad.sum()),modes=';'.join(sorted(mode.unique())),stored_pnl_rub=g.loc[closed,'pnl_rub'].sum(min_count=1) if 'pnl_rub' in g else None,stored_pnl_pct_sum=g.loc[closed,'pnl_pct'].sum(min_count=1) if 'pnl_pct' in g else None))
        for _,v in g[opened&~closed].iterrows():
            unresolved.append(dict(file=fname,name=name,asset=asset,day=v[daycol],entry=v[entry],side=v.side,status=v.get('status',v.get('note',''))))
pd.DataFrame(legacy).to_csv(OUT/'legacy_inventory.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(unresolved).to_csv(OUT/'legacy_unresolved.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(audit['days']).to_csv(OUT/'observation_days.csv',index=False,encoding='utf-8-sig')
def table(df,cols):
    def fmt(v):
        if pd.isna(v):return '—'
        return f'{v:.3f}' if isinstance(v,float) else str(v).replace('|','/').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(fmt(v) for v in row)+' |' for row in df[cols].itertuples(index=False,name=None)])
text='''# Состояние тестирования на 18 ноября 2026 года

Срез состояния нового наблюдателя: 14:00:31 МСК; аудит котировок: до 14:01:02 МСК.
Сервер и cocoa-research-variants работают. Ошибок последнего опроса нет. Это не означает, что каждое правило может сейчас входить в позицию.

## Перерыв в наблюдениях

Последний снимок до перерыва: **11 ноября 12:19:42 МСК**. Первый после: **18 ноября 13:57:59 МСК**.
Разрыв **7 дней 1 час 38 минут**. С 12 по 17 ноября файлов снимков нет. Эти дни нельзя считать пройденным фронт-тестом.
Журнал загрузок заканчивает предыдущую рабочую загрузку 11 ноября в 12:20:06, далее видны попытка загрузки 18 ноября в 13:44 и текущая в 13:57.
Сам по себе журнал не устанавливает причину отключения; пользователь сообщил об отключении за неоплату.

## Результаты 25 правил нового наблюдателя

Только виртуальные сделки по наблюдаемым котировкам. Проценты — от номинала входа после модельной комиссии, не доходность депозита. Сумма процентов — сумма результатов, без капитализации и без портфельных весов. В таблице ниже отдельно исключены две сделки, пересёкшие недельный разрыв; исходные записи сохранены.
Остальные сделки тоже имеют ограничения исполнения: опрос раз в ~30 секунд, запаздывание выхода, отсутствие измерения очереди. «Без недельного разрыва» не означает идеальное исполнение.

'''
text+=table(summary,['name','asset','closed','sum_pct','mean_pct','interrupted_closed','open','pairs'])
text+='\n\n## Сделки, пересёкшие отключение\n\n'
text+=table(exits[exits.interrupted],['key','entry_at','known_at','entry','exit','net_pct','exit_delay_s'])
text+='''

Оба входа 11 ноября, плановый выход 11 ноября в 21:29 МСК. Наблюдатель закрыл их только 18 ноября в 13:57:59 по первой доступной свежей котировке. Прибыль около +5.4% возникла при незапланированном удержании через простой. Нельзя приписывать её эффективности исходного внутридневного правила. Денежных заявок эти записи не означают.

## Текущее состояние правил

- **Какао:** утренние окна входа 18 ноября пропущены из-за позднего запуска. Две зависшие виртуальные позиции закрыты. В скачанном состоянии открытых позиций нового наблюдателя нет.
- **Кофе:** все семь правил блокируют новые входы `contract_metadata_or_expiry_block`. Текущий KCX6 истекает 19 ноября. Код запрещает новые входы за два календарных дня до экспирации; переключение контракта разрешено только до 07:00 МСК. После запуска днём переключение сегодня не состоялось. Нужно проверить автоматический переход в следующем утреннем окне; пока не утверждаем, что он уже выполнен.
- **Сок:** последние снимки на момент аудита не прошли требование возраста котировки <=60 секунд. Последняя проверенная котировка имела возраст около 537 секунд. Это блокирует действия, хотя запросы к API успешно выполняются; это не доказательство отсутствия торгов по всему рынку.
- **Чистая цена:** пяти сигнальным вариантам требуется не менее 20 предыдущих дней собственной mid-истории. Сбор начался 9 ноября и прервался 11-го; необходимого прогрева нет. У кофе дополнительно действует блокировка контракта. Вариант Тишины по mid не использует этот 20-дневный прогрев.
- `last_skip` в состоянии — последняя записанная причина, а не непрерывная трассировка; дата состояния некоторых правил осталась 11 ноября, поскольку проверка котировки/контракта происходит раньше обновления дня.

## Старый контур тестирования

38 таймеров активны и ожидают расписания. Их службы `inactive/dead` между запусками не означают сами по себе поломку. Но утренние и дневные длительные наблюдатели в момент проверки не работали; следующий их запуск по таймерам — 19 ноября. Вечерний Закат запланирован на 18 ноября 20:25. Пропущенный день автоматически не превращается в наблюдённые сделки.
Старые журналы скачаны отдельно, без смешивания с новым движком. Ниже инвентаризация с 5 ноября: это количество записей и сохранённый PnL, не проверенный портфель. Циклы могут перекрываться, результаты могут включать реконструкции, правила и размеры позиций отличаются.

'''
text+=table(pd.DataFrame(legacy),['name','asset','through_day','rows','closed_records','unresolved','flagged_rows','stored_pnl_rub'])
text+='\n\nНезавершённые записи старого контура (это записи журнала, не подтверждённые брокерские позиции):\n\n'
text+=table(pd.DataFrame(unresolved),['name','asset','day','entry','side']) if unresolved else 'Нет.'
text+='''

## Вывод

Тестирование действительно шло до 11 ноября, но непрерывного теста до 18 ноября не было. Сегодня сбор возобновился; часть стратегий блокирована условиями данных/контракта/времени, а старые дневные службы ждут нового расписания.
По нескольким завершённым сделкам нельзя пересматривать долгосрочный рейтинг. Особенно нельзя объявлять лидерами два варианта какао из-за прибыли за время отключения. Нулевое число сделок у Тишины означает отсутствие наблюдённых исполнений, а не доказанный нулевой результат или плохую стратегию.
Настройки, сервисы и торговые правила при этой проверке не менялись. Исторические журналы не переписывались, пропуски не дорисовывались.

Артефакты: strategy_summary.csv — все 25 правил; closed_trades.csv — каждая закрытая сделка с флагом interrupted; since_previous_report.csv — закрытия после среза 9 ноября; legacy_inventory.csv и legacy_unresolved.csv — старый контур; observation_days.csv — покрытие по дням; raw/ — скачанные источники.
'''
(OUT/'report_ru.md').write_text(text,encoding='utf8')
pd.DataFrame([dict(file=str(p.relative_to(OUT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in RAW.iterdir() if p.is_file()]).to_csv(OUT/'manifest.csv',index=False)
print(summary[['key','closed','sum_pct','interrupted_closed','pairs']].to_string(index=False))
print('LEGACY',pd.DataFrame(legacy).to_string(index=False))
print('UNRESOLVED',json.dumps(unresolved,ensure_ascii=True))
print('new since previous:',len(recent),'all exits:',len(exits),'normal:',int((~exits.interrupted).sum()))
