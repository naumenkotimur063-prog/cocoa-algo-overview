"""Read-only analysis of the downloaded 2026-11-04 server snapshot."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SNAP = ROOT / 'server_2026-11-04'
DATA = SNAP / 'data'
OUT = ROOT / 'server_analysis_2026-11-04'
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(SNAP))
from src.specs import SPECS
from src.dawn_variants import VARIANTS

CUTOFF = '2026-11-03'
groups = []
quality = []

def add(name, family, asset, frame, since):
    frame = frame.copy()
    frame['strategy'], frame['family'], frame['asset'] = name, family, asset
    frame['since'] = since
    groups.append(frame)

for v in VARIANTS.values():
    p = DATA / f"dawn{v['sfx']}_journal.csv"
    d = pd.read_csv(p)
    quality.append({'file':p.name,'rows':len(d),'duplicates':int(d.duplicated(['date','asset']).sum())})
    for asset in v['assets']:
        g = d[d.asset == asset].copy()
        sp = SPECS[asset]
        g['day'] = g['date'].astype(str)
        g['observed'] = (g.bid.notna() & g.ask.notna()
                         & ~g.status.fillna('').str.contains('восстанов'))
        g['mode'] = np.where(g.observed, 'shadow', 'reconstructed_or_unverified')
        g['closed_trade'] = g.side.ne(0) & g.price_entry.notna() & g.price_exit.notna()
        g['rub1'] = g.side * (g.price_exit-g.price_entry) * sp.point_value - g.price_entry.map(sp.cost_rt)
        g['pct'] = g.rub1 / (g.price_entry*sp.point_value)*100
        g.loc[~g.closed_trade, ['rub1','pct']] = np.nan
        g['start'] = g.day + 'T' + ('10:30:20' if v['cut']==630 else '11:00:20')
        g['end'] = g['exit_at']
        g['valid'] = True
        g['sequential'] = True
        add(v['name'], 'dawn', asset, g, v['since'])

ambush_names = {'ambush_journal.csv':'ЗАСАДА', 'ambush_dawn_journal.csv':'ЗАСАДА НА РАССВЕТЕ',
 'ambush_scale_journal.csv':'ЗАСАДА ПО ШКАЛЕ', 'ambush_scale_late_journal.csv':'ЗАСАДА ПО ШКАЛЕ 11:45',
 'ambush_filter_journal.csv':'ЗАСАДА С ФИЛЬТРОМ'}

def sequential(g):
    """Reserve each selected slot even if it never filled. Never select by future profit."""
    chosen = pd.Series(False,index=g.index)
    for day, gg in g[g.valid].groupby('day'):
        free = pd.Timestamp.min
        for idx, r in gg.sort_values('start').iterrows():
            at = pd.Timestamp(r.start)
            if at < free:
                continue
            chosen.loc[idx] = True
            free = pd.Timestamp(r.end) if r.closed_trade and pd.notna(r.end) else at + pd.Timedelta(minutes=60)
    return chosen

for fname, label in ambush_names.items():
    d = pd.read_csv(DATA/fname)
    sp = SPECS['COCOA']
    d['valid'] = ~d.note.fillna('').str.startswith('прервано')
    d['closed_trade'] = d.fill_cross_at.notna() & d.exit_px_cross.notna() & d.side.ne(0)
    d['rub1'] = d.side*(d.exit_px_cross-d.limit_price)*sp.point_value-d.limit_price.map(lambda p: sp.cost_rt(p,True,False))
    d['pct'] = d.rub1/(d.limit_price*sp.point_value)*100
    d.loc[~d.closed_trade, ['rub1','pct']] = np.nan
    d['start'] = d.opened_at
    d['end'] = (pd.to_datetime(d.fill_cross_at,format='mixed')+pd.Timedelta(minutes=60)).astype('str')
    d['sequential'] = sequential(d)
    quality.append({'file':fname,'rows':len(d),'duplicates':int(d.duplicated('cycle_id').sum()),
                    'interrupted':int((~d.valid).sum()),'real_order_ids':int(d.real_order_id.notna().sum())})
    add(label,'ambush','COCOA',d,'2026-09-18')

for fname,label in [('dusk_journal.csv','ЗАКАТ'),('dusk_morning_journal.csv','ТИШИНА')]:
    d = pd.read_csv(DATA/fname)
    quality.append({'file':fname,'rows':len(d),'duplicates':int(d.duplicated(['asset','slot_at']).sum())})
    for asset,g in d.groupby('asset'):
        g=g.copy()
        g['valid']=~g.note.fillna('').str.startswith('прервано')
        g['closed_trade']=g.side.ne(0)&g.pnl_pct.notna()&g.exit_at.notna()
        g['rub1'],g['pct']=g.pnl_rub,g.pnl_pct
        g['start'],g['end']=g.slot_at,g.exit_at
        g['sequential']=sequential(g)
        add(label,'dusk',asset,g,'2026-09-20' if label=='ТИШИНА' else '2026-09-19')

d=pd.read_csv(DATA/'noon_journal.csv')
d['day']=d.date
d['valid']=True
d['closed_trade']=d.side.ne(0)&d.pnl_pct.notna()
d['rub1'],d['pct']=d.pnl_rub,d.pnl_pct
d['start'],d['end']=d.entry_at,d.exit_at
d['sequential']=True
add('ПОЛДЕНЬ','noon','COCOA',d,'2026-09-19')

keep=['strategy','family','asset','since','day','mode','closed_trade','rub1','pct','start','end','valid','sequential']
allrows=pd.concat([g.reindex(columns=keep) for g in groups],ignore_index=True)
allrows.to_csv(OUT/'normalized_cycles.csv',index=False)
summaries=[]
daily_frames=[]
rng=np.random.default_rng(20261104)

for (name,asset),g in allrows.groupby(['strategy','asset'],sort=False):
    since=g.since.iloc[0]
    for period,lo in [('all','2026-09-08'),('since_rules',since),('october','2026-10-01'),('after_fix','2026-11-03')]:
        hi='2026-10-31' if period=='october' else CUTOFF
        for mode in ['all','shadow','reconstructed']:
            base=g[g.valid & g.day.between(lo,hi)]
            if mode=='shadow': base=base[base['mode']=='shadow']
            if mode=='reconstructed': base=base[base['mode'].ne('shadow')]
            for selection in ['all_cycles','sequential']:
                b=base if selection=='all_cycles' else base[base.sequential]
                t=b[b.closed_trade].copy()
                daily=t.groupby('day')[['rub1','pct']].sum().reindex(sorted(b.day.unique()),fill_value=0)
                n=len(t); net=float(t.rub1.sum()); pos=float(t.loc[t.rub1>0,'rub1'].sum()); neg=float(-t.loc[t.rub1<0,'rub1'].sum())
                equity=np.r_[0,daily.rub1.cumsum().to_numpy()]
                dd=float((equity-np.maximum.accumulate(equity)).min())
                mean=float(t.pct.mean()) if n else None
                ci=[None,None]
                # Resample full days (including empty observed days), retaining within-day dependence.
                if n and len(daily)>1:
                    dayn=t.groupby('day').size().reindex(daily.index,fill_value=0).to_numpy()
                    idx=rng.integers(0,len(daily),size=(4000,len(daily)))
                    den=dayn[idx].sum(axis=1); num=daily.pct.to_numpy()[idx].sum(axis=1)
                    boot=num[den>0]/den[den>0]
                    ci=[float(v) for v in np.quantile(boot,[.025,.975])]
                summaries.append(dict(strategy=name,asset=asset,period=period,mode=mode,selection=selection,
                    from_date=b.day.min() if len(b) else None,to_date=b.day.max() if len(b) else None,
                    days=len(daily),slots=len(b),trades=n,net_rub1=net,mean_pct=mean,
                    sum_pct=float(t.pct.sum()),win_pct=float((t.rub1>0).mean()*100) if n else None,
                    profit_factor=pos/neg if neg else None,dd_rub1=dd,
                    worst_rub1=float(t.rub1.min()) if n else None,best_rub1=float(t.rub1.max()) if n else None,
                    ci_low=ci[0],ci_high=ci[1],net_without_best=net-float(t.rub1.max()) if n else 0))
                if period=='all' and mode=='all':
                    ddaily=daily.reset_index();ddaily['strategy']=name;ddaily['asset']=asset;ddaily['selection']=selection
                    daily_frames.append(ddaily)

s=pd.DataFrame(summaries)
s.to_csv(OUT/'summary.csv',index=False)
pd.concat(daily_frames,ignore_index=True).to_csv(OUT/'daily.csv',index=False)
pd.DataFrame(quality).to_csv(OUT/'quality.csv',index=False)
allrows[(allrows.day>CUTOFF)&allrows.closed_trade].to_csv(OUT/'partial_2026-11-04.csv',index=False)

def table(frame):
    cols=['strategy','asset','trades','net_rub1','mean_pct','win_pct','profit_factor','dd_rub1','ci_low','ci_high']
    return frame[cols].round(3).to_string(index=False)

for mode in ['all','shadow']:
    print('\nALL TIME',mode,'SEQUENTIAL\n'+table(s[(s.period=='all')&(s['mode']==mode)&(s.selection=='sequential')]))
print('\nOCTOBER SEQUENTIAL\n'+table(s[(s.period=='october')&(s['mode']=='all')&(s.selection=='sequential')]))
print('\nQUALITY',json.dumps(quality,ensure_ascii=False))

manifest=[]
for p in sorted(SNAP.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts:
        manifest.append({'file':str(p.relative_to(SNAP)),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
pd.DataFrame(manifest).to_csv(OUT/'manifest.csv',index=False)

def md_table(frame, columns):
    lines=['| '+' | '.join(label for _,label in columns)+' |',
           '| '+' | '.join('---' for _ in columns)+' |']
    for _,row in frame.iterrows():
        cells=[]
        for key,_ in columns:
            v=row[key]
            if pd.isna(v): cells.append('—')
            elif isinstance(v,(float,np.floating)): cells.append(f'{v:+.2f}' if key in ['net_rub1','mean_pct','dd_rub1','ci_low','ci_high'] else f'{v:.2f}')
            else: cells.append(str(v))
        lines.append('| '+' | '.join(cells)+' |')
    return '\n'.join(lines)

cols=[('strategy','Стратегия'),('asset','Инструмент'),('trades','Сделок'),('net_rub1','Итог ₽/1 контракт'),
      ('mean_pct','Средняя %'),('win_pct','Побед %'),('dd_rub1','Просадка ₽')]
full=s[(s.period=='all')&(s['mode']=='all')&(s.selection=='sequential')]
shadow=s[(s.period=='since_rules')&(s['mode']=='shadow')&(s.selection=='sequential')]
raw=s[(s.period=='all')&(s['mode']=='all')&(s.selection=='all_cycles')]
october=s[(s.period=='october')&(s['mode']=='all')&(s.selection=='sequential')]
report='''# Сервер: аудит и все стратегии — 04.11.2026

## Вывод для решения о реальных деньгах

Ни одна стратегия пока не получила достаточно убедительного подтверждения на серверных наблюдениях для обычного боевого запуска. Первыми кандидатами для дальнейшей проверки являются РАССВЕТ РАНО и РАССВЕТ РАНО ДО ICE на какао. Это почти одна и та же экспозиция с разными выходами; их нельзя считать двумя независимыми источниками прибыли.

Оба ранних варианта положительны за октябрь и за наблюдавшийся период после даты введения правил. Однако это всего 15 завершённых сигналов на вариант после введения правил; 95%-й ориентировочный дневной bootstrap-интервал средней прибыли включает ноль. Сначала нужно исправить исполнительный код и подтвердить работу заявок на имитаторе/тестовом окружении. Если затем проводить денежный пилот, это отдельный эксперимент с минимальным размером и заранее заданными условиями остановки, а не масштабирование доказанной стратегии.

Остальные: старые ЗАСАДЫ исключить из кандидатов на деньги; ПОЛДЕНЬ и ДО СХОЖДЕНИЯ оставить для исследований; ЗАКАТ не дал исполнений; ТИШИНА нуждается в исправлении симуляции и новом наблюдении после исправления календаря.

## Что проверено

- Подключение по SSH; время сервера Europe/Moscow, uptime около 54 дней, диск занят на 29%.
- 37 включённых таймеров cocoa; на момент проверки systemd не показывает failed units. Inactive/dead у завершившихся одноразовых задач — нормальное состояние.
- Команды всех 37 сервисов, действующие конфигурации systemd, текущие процессы, корневой и пользовательский cron для этих стратегий.
- Серверные src/scripts, основные журналы, логи и резервные CSV. Данные и код скачаны в ../server_2026-11-04; приватные ключи и .env не копировались.
- Проверенные сервисы работают как enter/exit/watch/session/backfill/catchup без --live. В пяти журналах старой Засады нет real_order_id. Файлы live_* состояния не найдены. Свидетельств реальных алгоритмических сделок в этих контурах не найдено; это не сверка всей брокерской истории или ручных сделок.
- Изменений сервера, перезапусков и торговых запросов не выполнялось.

Логи содержат таймауты и периоды отсутствия свежих котировок, хотя systemd считает задачи успешными. Успешный exit-код процесса не доказывает полноту наблюдений. 4 ноября утренняя ТИШИНА закончилась в 09:20 после 20 минут устаревших котировок.

## Методика и границы

Снимок сделан вечером 4 ноября; общий завершённый период таблиц — **08.09–03.11.2026**. Закрытые записи 4 ноября сохранены отдельно в partial_2026-11-04.csv: полный день ещё не завершился. По разным стратегиям даты первого наблюдения и число доступных дней отличаются.

Все рублёвые значения приведены к **одному контракту в позиции**, чтобы qty=2 у кофе и отчёты на 8 контрактов не искажали сравнение. Это модельный PnL после издержек из specs.py, до налогов, финансирования и фактического проскальзывания. Это не выписка брокера. Для Рассветов PnL пересчитан из цен; для старой Засады — по критерию cross, пассивный вход и рыночный выход; для новых контуров использованы записанные pnl_rub/pnl_pct. Модель местами может повторно учитывать спред, уже включённый в bid/ask, а постоянная стоимость пункта у кофе/сока не воспроизводит историческую валютную переоценку.

**Средняя % — результат сделки от её номинала, а не доходность депозита.** Итог ₽ — сумма результатов при фиксированном одном контракте. Просадка считается по закрытым результатам на конец наблюдавшегося дня; внутридневные и плавающие убытки в неё не входят.

Для циклических стратегий построен приблизительный последовательный пересчёт: выбирается первый доступный слот, деньги/заявка заняты до выхода или до окончания 60-минутного ожидания. Неисполненные заявки тоже занимают окно. Это исключает выбор только удачных будущих исполнений. Пересчёт использует уже записанные теневые цены и слоты; не воспроизводит биржевую очередь, задержки отмены, точное расписание нового процесса и отсутствующие наблюдения. Прерванные циклы исключены; в реальной торговле они могли бы оставить риск. Статистику такой проекции нельзя называть результатом фактической торговли.

Восстановленные и ранние пересчитанные дни включены только в таблицу «всё время» и отдельно показаны в CSV. Они не являются независимой проверкой текущего правила. Для Рассвета «наблюдавшиеся» означает наличие bid/ask и отсутствие отметки восстановления; это полезный фильтр качества, но не гарантия неизменности записи или полного out-of-sample.

## Весь завершённый период: последовательная модель

'''+md_table(full,cols)+'''

У ТИШИНЫ и ЗАКАТА особенно мало последовательных исполнений. Ноль сделок означает отсутствие проверенного результата, а не отсутствие риска.

## Наблюдавшиеся записи после даты введения правил

Периоды отсечены по since в серверном реестре вариантов; для новых семейств использованы даты их введения из кода/документации. Для циклических стратегий это наблюдавшаяся часть той же последовательной проекции, а не новый отдельный бэктест с другими начальными условиями.

'''+md_table(shadow,cols)+'''

РАССВЕТ РАНО: +385.79 ₽, после удаления лучшей сделки остаётся +190.66 ₽. РАНО ДО ICE: +379.79 ₽, без лучшей сделки +215.66 ₽. Это лучше зависимости от одной удачной сделки, но не устраняет малый размер выборки. У ГИБРИДА кофе наблюдавшийся плюс после удаления лучшей сделки становится отрицательным.

## Отдельно октябрь

'''+md_table(october,cols)+'''

Октябрь отрицателен у большинства Рассветов. Поэтому выбор по всему сентябрьскому плюсу переоценивает свежий результат. Не следует усреднять и выбирать победителя из множества вариантов, игнорируя число проверенных гипотез.

## Почему стандартная сумма всех циклов вводит в заблуждение

Следующая таблица содержит все закрытые циклы, в том числе одновременные позиции. Рубли здесь — сумма отдельных гипотетических контрактов, а не результат последовательного счёта с одним контрактом.

'''+md_table(raw,[('strategy','Стратегия'),('asset','Инструмент'),('trades','Циклов с исполнением'),('net_rub1','Сумма ₽'),('mean_pct','Средняя %')])+'''

Например, ТИШИНА на какао выглядит как +860.58 ₽ по 67 перекрывающимся циклам, но последовательная проекция даёт два исполнения и −112.93 ₽. Сок: +2990.59 ₽ по всем циклам, но только пять последовательных исполнений и +188.20 ₽; из наблюдавшихся последовательных исполнений — ноль. Такие числа не подтверждают готовность стратегии.

## Ошибки и несоответствия

### 1. ТИШИНА: восстановление может считать цель после обязательного выхода

В scripts/dusk_live.py reconstruct() берёт `after = day[day.index > ft]` и ищет целевую цену до конца всего дня. Ограничения `day.index <= end` в поиске цели нет. Для утренней сделки это позволяет выбрать прибыльный выход уже после завершения утреннего окна.

Прямой пример из текущего журнала: 09.09.2026, какао, исполнение 11:17, целевой выход 14:06, хотя обычный утренний выход должен быть до открытия ICE. Найдены 29 восстановленных целевых выходов позже обычного утреннего окна; число не является автоматически числом ошибок, поскольку часть дней могла быть действительно тихой. Сам дефект ограничения времени в коде подтверждён. Положительные восстановленные результаты ТИШИНЫ требуют повторного расчёта по ограниченному окну.

### 2. ТИШИНА: календарь исправлен только 2 ноября вечером

Время изменения серверного dusk_live.py — 02.11.2026 18:50 МСК. Комментарии описывают преждевременную проверку ICE и ошибочное продление утреннего режима на весь день. Сессия 2 ноября прошла до установки этой версии; первым полным наблюдаемым днём после исправления является 3 ноября. 4 ноября утренний процесс завершился по устаревшей котировке. Достаточной новой проверки после исправления нет. Backfill добавляет отсутствующие слоты и сам по себе не доказывает исправления всех ранее записанных ошибочных строк.

Дополнительно окно ожидания в poll_cycle проверяется после условия исполнения: запоздавший опрос способен объявить исполнение уже после срока заявки. Надёжность результата зависит и от частоты опроса.

### 3. Полдень: часы фиксированы

Диапазон 11:45–12:44 в коде не пересчитывается по календарю ведущей биржи. Официальная карточка ICE указывает для Cocoa 04:45–13:30 по Нью-Йорку; отдельные переходные недели и праздничные исключения требуют биржевого календаря, а не одной постоянной московской отсечки. Текущий ноябрьский процесс не обязательно измеряет заявленный «первый час ICE».

### 4. Реальное исполнение остаётся непригодным для бесконтрольного запуска

На сервере подтверждены те же дефекты общего live_exec.py и вызывающих процессов:

- Ошибка запроса позиций/заявок может превратиться в пустой результат и разрешить запуск.
- flatten() отправляет один контракт вместо полного найденного объёма и не подтверждает нулевую позицию после закрытия.
- cancel() удаляет локальную запись даже после неуспешной отмены.
- Рассвет и Полдень при отсутствии подтверждения сделки могут использовать котировку вместо факта исполнения, затем отправить противоположную заявку.
- В Рассвете нет finally вокруг удержания позиции; в Полдне STOP не проверяется во время удержания. В Тишине обработка STOP находится после успешного получения котировки.
- Две лимитки Тишины не являются атомарным OCO: могут исполниться обе до отмены второй.
- Локальный лимит реализованного убытка не ограничивает плавающий убыток, общий счёт и несколько параллельных процессов.

### 5. Наблюдения и версии

В основных журналах Рассвета не найдено дублей date+asset; в циклических — дублей идентификаторов/asset+slot. У пяти Засад исключены соответственно 27, 49, 27, 50 и 74 прерванных цикла. Это потери наблюдений, а не подтверждённые нулевые результаты.

Серверный src совпадает с локальным по SHA256 на момент анализа, но рабочие scripts отличаются. Действующие unit-файлы сохранены отдельно от deploy-шаблонов. README и заголовки файлов отстают от наличия команды live.

## Исторический бэктест до серверных наблюдений

В локальном data/backtest_all/summary.csv сохранена история примерно до 17.09.2026: основной Рассвет какао 218 сделок, +0.449% в среднем, кофе 154, +0.420%; Рано какао 215, +0.524%; Рано до ICE 215, +0.561%; Гибрид кофе 131, +0.671%. Все пять старых Засад отрицательны после исправления симуляции.

Эти цифры не пересчитаны в данном аудите. Их нельзя складывать с серверным форвардом: периоды пересекаются, а варианты и пороги выбирались по этой истории. Сама документация бэктеста отмечает использование полного объёма текущего дня при выборе исторического контракта, что утром недоступно.

## Файлы для дальнейшей проверки

- summary.csv — все 20 комбинаций стратегия/инструмент, периоды, источники и два способа учёта позиций.
- daily.csv — дневной PnL и проценты по всем циклам и последовательной проекции.
- normalized_cycles.csv — нормализованные записи с источником, временем и признаком выбранного последовательного слота.
- quality.csv — дубли, прерванные циклы и идентификаторы реальных заявок.
- partial_2026-11-04.csv — закрытые результаты ещё не завершившегося дня.
- manifest.csv — размеры и SHA256 файлов снимка; снимок получен последовательным копированием, не атомарной остановкой процессов.
- ../analyze_server_snapshot.py — воспроизводимый анализ без запросов к брокеру.

Bootstrap-интервалы в summary.csv получены 4000 повторными выборками наблюдавшихся дней с сохранением зависимости циклов внутри дня. Они ориентировочные: не учитывают зависимость между днями, подбор вариантов и ошибки исходных данных. При 1–5 сделках они не дают надёжной оценки.

Справочные источники: [официальная карточка ICE Cocoa](https://www.ice.com/products/7/Cocoa-Futures); [SEC/Investor.gov о гипотетических результатах](https://www.investor.gov/introduction-investing/general-resources/news-alerts/alerts-bulletins/investor-bulletins-47). Бэктест не является фактическим торговым результатом.
'''
(OUT/'report_ru.md').write_text(report,encoding='utf8')

html='<!doctype html><html lang="ru"><meta charset="utf-8"><title>Стратегии: сервер 04.11.2026</title><style>body{font:15px system-ui;margin:30px;max-width:1500px;color:#18212b}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border:1px solid #ccc;text-align:right}th{background:#eef3f7}h1{font-size:25px}</style><h1>Серверные стратегии: 08.09–03.11.2026</h1><p>Теневые и восстановленные данные. ₽ на один контракт; проценты от номинала сделки. Это не доходность депозита. Подробные ограничения и выводы — в report_ru.md.</p>'
for title,frame in [('Последовательная проекция: весь период',full),('Наблюдавшиеся после даты введения правил',shadow),('Октябрь: последовательная проекция',october),('Все перекрывающиеся циклы: не результат одного счёта',raw)]:
    html+='<h2>'+title+'</h2>'+frame[[k for k,_ in cols]].rename(columns=dict(cols)).round(3).to_html(index=False)
(OUT/'tables.html').write_text(html,encoding='utf8')
