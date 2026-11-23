"""Supplementary diagnostics and Russian report; never changes strategy rules."""
from pathlib import Path
import sys,json,hashlib,math,itertools,html
from datetime import datetime,timezone
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research_variants import RULES,BASES,Day,registry_hash,fresh_book_gate
from src.specs import SPECS
from src.session_clock import leader_window,CalendarUnavailable
from reports.run_variant_experiments import OUT,dump,metrics,holm,blocks,SEED

OBS=OUT/'forward_observed/data/research_variants/forward'

def forward():
    state=json.loads((OBS/'state.json').read_text(encoding='utf8'))
    events=pd.read_json(OBS/'events.jsonl',lines=True,convert_dates=False)
    exits=events[events.kind.eq('paper_exit')].copy();entries=events[events.kind.eq('paper_entry')].copy()
    dump(events,'forward_events.csv');dump(exits,'forward_closed_trades.csv')
    rows=[];position=[];quality=[];quote_frames={a:[] for a in SPECS};snapshots=0
    for p in sorted(OBS.glob('snapshots_*.jsonl')):
        with p.open(encoding='utf8') as f:
            for line in f:
                try:j=json.loads(line)
                except json.JSONDecodeError:continue
                q=j['quote'];asset=j['asset'];known=pd.Timestamp(j['known_at']);qtime=pd.Timestamp(q['timestamp']);age=(known-qtime).total_seconds()
                q=dict(q,tick=SPECS[asset].tick)
                spread=(q['ask']-q['bid'])/SPECS[asset].tick
                ok=0<=age<=60 and 0<q['bid']<q['ask']
                gate=fresh_book_gate(q,j['book'],known)
                quote_frames[asset].append(dict(known_at=known,quote_time=qtime,age_s=age,bid=q['bid'],ask=q['ask'],mid=(q['bid']+q['ask'])/2,valid=ok,spread_ticks=spread,book_gate=gate))
                snapshots+=1
    for asset,ls in quote_frames.items():
        q=pd.DataFrame(ls).sort_values('known_at').reset_index(drop=True);quote_frames[asset]=q
        quality.append(dict(asset=asset,snapshots=len(q),valid_quote_pct=q.valid.mean()*100,book_gate_pct=q.book_gate.mean()*100,median_age_s=q.age_s.median(),age_p95_s=q.age_s.quantile(.95),median_spread_ticks=q.loc[q.valid,'spread_ticks'].median(),max_poll_gap_s=q.known_at.diff().dt.total_seconds().max(),from_at=q.known_at.min(),to_at=q.known_at.max()))
    markouts=[]
    for _,v in entries.iterrows():
        r=next(x for x in RULES if x.key==v.key);q=quote_frames[r.asset];start=pd.Timestamp(v.known_at)
        for minutes in [1,5,15]:
            target=start+pd.Timedelta(minutes=minutes);z=q[(q.known_at>=target)&(q.known_at<=target+pd.Timedelta(seconds=60))&q.valid]
            if not len(z):continue
            w=z.iloc[0];xp=w.bid if v.side>0 else w.ask
            markouts.append(dict(key=v.key,asset=r.asset,entry_at=v.known_at,horizon_minutes=minutes,observed_at=w.known_at,delay_s=(w.known_at-target).total_seconds(),side=v.side,entry=v.entry,liquidation_quote=xp,gross_markout_pct=v.side*(xp/v.entry-1)*100,note='snapshot markout, not an executed fill'))
    for r in RULES:
        u=exits[exits.key.eq(r.key)];en=entries[entries.key.eq(r.key)];ev=events[events.key.eq(r.key)]
        pos=state['rules'].get(r.key,{}).get('position')
        if pos:position.append(dict(key=r.key,name=r.name,asset=r.asset,**pos))
        v=pd.to_numeric(u.get('net_pct',pd.Series(dtype=float)),errors='coerce').dropna()
        rows.append(dict(key=r.key,name=r.name,asset=r.asset,hypothesis=r.hypothesis,started_at=state['started_at'],through=state['last_poll_at'],entries=len(en),closed=len(v),open=int(bool(pos)),sum_pct=v.sum(),mean_pct=v.mean() if len(v) else np.nan,worst_pct=v.min() if len(v) else np.nan,best_pct=v.max() if len(v) else np.nan,pairs=int(ev.kind.eq('paper_pair').sum()),cancels=int(ev.kind.eq('paper_cancel').sum()),skips=int(ev.kind.eq('skip').sum()),note='virtual BBO snapshot results; polling/queue/commissions are model assumptions'))
    dump(pd.DataFrame(rows),'forward_summary.csv');dump(pd.DataFrame(position),'forward_open_positions.csv');dump(pd.DataFrame(quality),'forward_quote_quality.csv');dump(pd.DataFrame(markouts),'forward_markouts.csv')
    skips=events[events.kind.eq('skip')].groupby(['key','reason']).size().reset_index(name='events');dump(skips,'forward_skips.csv')
    summary=dict(exported_through=state['last_poll_at'],observer_started=state['started_at'],polls=state['polls'],snapshot_rows=snapshots,closed_paper_trades=len(exits),open_paper_positions=len(position),last_errors=state['errors'],registry_hash=state['registry_hash'])
    (OUT/'forward_status.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    return pd.DataFrame(rows)

def search_diagnostics():
    rows=[];nulls=[];censor=[]
    for asset in SPECS:
        p=OUT/f'trades/{asset}_archive_front.csv';t=pd.read_csv(p);lo=pd.to_datetime(t.date).min();hi=pd.to_datetime(t.date).max();idx=pd.date_range(lo,hi)
        z=t.pivot_table(index='date',columns='key',values='net',aggfunc='sum');z.index=pd.to_datetime(z.index);z=z.reindex(idx).fillna(0)
        # CSCV diagnoses only THIS frozen family, never the unknown older search.
        chunks=np.array_split(np.arange(len(z)),8)
        for combo in itertools.combinations(range(8),4):
            train=np.concatenate([chunks[i] for i in combo]);test=np.concatenate([chunks[i] for i in range(8) if i not in combo]);a=z.iloc[train];b=z.iloc[test]
            score=a.mean()/a.std(ddof=1).replace(0,np.nan);winner=score.idxmax();oos=b.mean()/b.std(ddof=1).replace(0,np.nan);rank=oos.rank(pct=True)[winner]
            rows.append(dict(asset=asset,train_blocks=str(combo),winner=winner,oos_percentile=rank,below_median=rank<=.5,scope='only current within-asset family; reused history; not full-project PBO'))
        rng=np.random.default_rng(SEED);x=z.to_numpy();sd=x.std(axis=0,ddof=1);sd=np.where(sd>0,sd,np.nan);obs=x.mean(0)/sd*np.sqrt(len(x))
        for L in [5,20]:
            ids=blocks(rng,len(x),2000,len(x),L);center=x-x.mean(0)
            sim=np.empty((len(ids),x.shape[1]))
            for k in range(x.shape[1]):sim[:,k]=center[:,k][ids].mean(1)/sd[k]*np.sqrt(len(x))
            maxima=np.nanmax(sim,axis=1)
            for i,key in enumerate(z.columns):nulls.append(dict(asset=asset,key=key,block=L,stat=obs[i],p_within_current_asset_family=(1+(maxima>=obs[i]).sum())/(len(maxima)+1),scope='centered block max-statistic; current trials only'))
        # Conservative bounds for strict-exit missing data, not dropped-trade winners.
        s=pd.read_csv(OUT/'execution_stress.csv');s=s[s.asset.eq(asset)&s.stress.eq('strict_exit')]
        for _,v in s.iterrows():
            for loss in [-3,-10,-30]:censor.append(dict(key=v.key,source=v.source,missing_exits=int(v.unresolved),assumed_missing_trade_pct=loss,closed_sum_pct=v.sum_pct,bounded_sum_pct=v.sum_pct+v.unresolved*loss,note='sensitivity only; losses are not guaranteed bounded'))
    dump(pd.DataFrame(rows),'current_family_cscv.csv');dump(pd.DataFrame(nulls),'current_family_null.csv');dump(pd.DataFrame(censor),'missing_exit_sensitivity.csv')

def component_audit():
    b=pd.read_parquet(ROOT/'data/cache/COFFEE_m1_front_ext.parquet');prev=None;prevclose=np.nan;rows=[]
    for date,g in b.groupby(b.begin.dt.normalize()):
        d=Day(date,g)
        try:op,cl=leader_window('COFFEE',date.date())
        except CalendarUnavailable:prev=None;continue
        p=d.before(660);first=d.a['open'][d.first-420] if d.first<660 else np.nan
        if prev and prev.secid==d.secid and 0<(date-prev.date).days<=4 and first>0 and p>0 and prevclose>0:
            night=np.log(first/prevclose)*100;morning=np.log(p/first)*100;evening=np.log(p/prevclose)*100
            rows.append(dict(date=str(date.date()),night_log_pct=night,morning_log_pct=morning,evening_log_pct=evening,identity_error=night+morning-evening))
        prev=d;prevclose=d.before(cl)
    dump(pd.DataFrame(rows),'coffee_components.csv')

def f(x,d=3):
    try:return f'{float(x):.{d}f}' if np.isfinite(float(x)) else '—'
    except (ValueError,TypeError):return str(x)

def mdtable(df,cols):
    sub=df[[c[0] for c in cols]].copy();sub.columns=[c[1] for c in cols]
    lines=['| '+' | '.join(sub.columns)+' |','|'+'|'.join(['---']*len(cols))+'|']
    for _,r in sub.iterrows():lines.append('| '+' | '.join(f(x) if isinstance(x,(float,np.floating)) else str(x) for x in r)+' |')
    return '\n'.join(lines)

def report():
    m=pd.read_csv(OUT/'metrics.csv');paired=pd.read_csv(OUT/'paired_improvements.csv');price=pd.read_csv(OUT/'price_scenarios.csv');cash=pd.read_csv(OUT/'cash_risk.csv');boot=pd.read_csv(OUT/'pnl_bootstrap.csv');fw=pd.read_csv(OUT/'forward_summary.csv');status=json.loads((OUT/'forward_status.json').read_text());reg=pd.DataFrame([dict(key=r.key,name=r.name,asset=r.asset,hypothesis=r.hypothesis,parent=r.parent) for r in RULES])
    allhist=m[(m.source=='archive_front')&(m.period=='all')].copy();recent=m[(m.source=='recent_causal')&(m.period=='all')].copy();causal=m[(m.source=='history_causal')&(m.period=='all')].copy()
    paired['p_holm_all_comparisons']=holm(paired.p_value.to_numpy())
    dump(paired,'paired_improvements.csv')
    coverage=[]
    descriptions={
        'C0':('Исправлено обычное открытие кофе 04:15 NY; переходные недели без notice пропускаются.','calendars partial','Нет полного архива праздников/экспирационных исключений ICE.'),
        'Q0':('Созданы 6 версий «Чистая цена», собираются BBO и markout; стаканные фильтры проверены.','data accumulating','Для сигнальных моделей нет 20+ дней исторических mid-якорей; свечи не заменяют BBO.'),
        'R0':('Целые контракты, резерв40%, лимит1% от5000руб/актив; статический рублёвый replay.','scenario tested','Исторические ГО/FX и внутридневные margin calls не восстановлены.'),
        'H1':('Призма ночи / Утренний луч против гибрида; проверено точное log-разложение.','tested','История уже использовалась; отдельные компоненты не доказывают улучшение.'),
        'E1':('Вечерний маяк: VWAP последних10мин до закрытия ICE.','tested','VWAP по минутным close×volume, не точный тиковый VWAP.'),
        'C1':('Восход за час / за полчаса до открытия ICE.','tested','Нельзя выбирать полчаса только за хороший недавний участок.'),
        'C2':('Тихая гавань: выход через60мин после открытия ICE.','tested','Рост Sharpe не равен росту дохода; недавний участок отрицателен.'),
        'T1':('Сито ликвидности: спред<=2тика, глубина>=3с каждой стороны, imbalance<=0.6, возраст<=60с.','forward collecting','Очередь и точные исполнения по snapshot недоступны; виртуальных наливов пока нет.'),
        'T2':('Песочные часы: hold60мин, исходный отступ1.5% и цель сохранены.','tested','В старой истории доход ниже baseline, в недавней нет наливов.'),
        'O1':('Пульс пробоя: RVOL>=1.5 по предшествующим20 сессиям, минимум10.','tested','На недавних контрактах средний результат отрицателен.'),
        'O2':('Защитный рубеж / Часовой спринт: противоположная граница / выход60мин.','tested','Уменьшение хвоста не обеспечивает положительный недавний результат.'),
        'N0':('Созданы Штиль новостей / Новостной фарватер; PIT gate проверен, при неизвестном календаре вход блокируется.','data missing','Полной point-in-time истории USDA/Бразилии/погоды нет. Текущий календарь нельзя задним числом выдавать за known_at.'),
        'V0':('Заморожены25правил; парные block5/20, Holm, current-family null и CSCV, хронологические срезы.','tested with limits','Полный старый поиск неизвестен; полного DSR/PBO проекта нет.')}
    for id,(work,state,limit) in descriptions.items():coverage.append(dict(hypothesis=id,work=work,status=state,limitation=limit))
    dump(pd.DataFrame(coverage),'hypothesis_coverage.csv')
    full=allhist.merge(recent[['key','trades','mean_pct','sum_pct','sharpe']],on='key',suffixes=('','_recent')).merge(fw[['key','closed','open','mean_pct','sum_pct']],on='key',suffixes=('','_forward'))
    dump(full,'comparison.csv')
    evidence=[]
    for r in RULES:
        if r.hypothesis=='baseline':verdict='исходная контрольная версия'
        elif r.book:verdict='ждать наливов и markout; историческое улучшение не измерено'
        elif r.news:verdict='нет PIT календаря; преимущество не измерено'
        elif r.quotes:verdict='собираются котировки; сигнальные mid-версии ожидают прогрева'
        else:
            p=paired[(paired.key==r.key)&(paired.source=='archive_front')&(paired.block==20)]
            verdict='рост среднего дохода не доказан после Holm' if len(p) and p.p_holm.iloc[0]>=.05 else 'проверить парное сравнение'
        evidence.append(dict(key=r.key,name=r.name,hypothesis=r.hypothesis,verdict=verdict))
    dump(pd.DataFrame(evidence),'verdicts.csv')
    lines=['# Проверка улучшений стратегий — результаты на 9 ноября 2026',
        '**Итог: ни одна новая версия пока не доказала превосходство по среднему доходу над своим исходным правилом после Holm по всем текущим парным сравнениям.** Это не значит, что все изменения бесполезны: некоторые уменьшают просадку, но жертвуют доходом. Наиболее полезны для дальнейшего наблюдения «Вечерний маяк», «Тихая гавань», «Пульс пробоя» и «Часовой спринт»; это исследовательские кандидаты, а не новые победители.',
        'Реализовано **25 версий: 6 контрольных и 19 новых**, включая 10 вариантов с изменением ценовых правил, 6 quote-версий, один стаканный фильтр и два новостных фильтра. Все 13 гипотез имеют явный статус в hypothesis_coverage.csv. Полностью проверить недоступные исторические стаканы/очередь и point-in-time новости не удалось; такие проверки не названы успешными.',
        '## Что рассчитано',
        f'Длинная история, три хронологических среза, отдельные контракты какао с выбором по прошлому объёму, реконструкция 21.09–04.11 по исходным контрактам, исполнение/издержки/прогрев, 2000 stationary bootstrap путей на365дней (блоки5/20, дополнительные0/0.10/0.25п.п.), десять режимов синтетических цен. Для каждого актива создано24×10={24*10} независимых от старых сигналов ценовых путей на126дней после70дней прогрева; на каждом заново рассчитаны сигналы и сделки всех соответствующих правил. В price_paths.csv {len(pd.read_csv(OUT/"price_paths.csv"))} строк model×scenario×path. Путей мало для точной оценки редких катастроф; p_loss имеет шаг1/24≈4.17%.',
        'Синтетические режимы: calendar-block5/20; волатильность0.6/1.8; тренд±0.15%log/день; скачки±3% с вероятностью8% за день; переключение волатильности; случайные знаки приращений; глубина5тиков+0.10п.п. Это чувствительность модели, а не прогноз рыночных вероятностей. Между активами пути не совместные; общую доходность портфеля из них не складываем.',
        'Метрики: среднее/медиана/крайние сделки, сумма, линейная годовая доходность, Sharpe/Sortino/Calmar, win rate, PF, DD, ES5%, исключение пяти лучших, break-even дополнительных издержек, месяцы/сезоны/стороны, корреляции на общем календаре, парные интервалы и Holm, диагностический CSCV и max-statistic текущего семейства. Рублёвые сценарии отделены от процентных.',
        '## Как читать проценты и сравнение со старыми отчётами',
        'Доходности — **проценты от номинала контракта**, DD — п.п. накопленного результата, годовой показатель=сумма×365/число календарных дней. Это не доходность депозита с плечом. Sharpe рассчитан по календарным дневным суммам с нулём в дни без сделок, sqrt365. Короткий недавний участок нельзя линейно экстраполировать как обещание годового дохода.',
        'Все исходные и изменённые правила пересчитаны одним новым движком: вход в первый реальный бар после сигнала не позже5мин, комиссия на две стороны и полтика на рыночную сторону; календарные пропуски; одна пара/позиция. Поэтому базовые цифры **не обязаны совпадать с архивными отчётами**. Архивы не перезаписаны. Парное сравнение ниже относится к этому движку и общей исходной истории.',
        'У закрытия может не быть сделок. Основная свечная модель сохраняет такую сделку и использует последнюю цену с явной меткой stale_last_proxy; это не доказанное исполнение. Иначе отбрасывание сделок без свежего бара искусственно меняло бы выборку. В strict_exit эти сделки остаются unresolved, а missing_exit_sensitivity.csv показывает их сценарные потери−3/−10/−30%. Эти числа не являются гарантированной границей риска. На длинной ORB-истории таких выходов71 из316: это существенное ограничение.',
        'Из какао исключена одна некорректная свеча 08.09.2026 23:30: close512.7 ниже low513.1. Исходный файл сохранён, исключение записано отдельно. Последняя цена/VWAP в свечах не заменяет реальные bid/ask. VWAP-опыт использует close×volume минутных баров.',
        '## Длинная история: контроль и новые ценовые правила',
        mdtable(allhist,[('name','Название'),('asset','Актив'),('trades','N'),('mean_pct','Средняя,%'),('annual_pct','Годовая,%'),('sharpe','Sharpe'),('sum_pct','Сумма,%'),('dd_pct','DD,п.п.'),('es05_pct','ES5%,%'),('worst_pct','Худшая,%'),('best_pct','Лучшая,%')]),
        '## Недавняя реконструкция по отдельным контрактам — 21 сентября–4 ноября',
        'Это пересчёт новых правил задним числом, **не наблюдавшийся форвард**. Контракт выбирается по суммарному объёму предыдущих3календарных дней; текущий дневной объём не используется. Скачать удалось392 contract-days, ошибок после повторения запросов нет. Полного исторического набора всех контрактов кофе/сока за старые годы нет, поэтому длинная склейка остаётся отдельным, менее надёжным источником.',
        mdtable(recent,[('name','Название'),('trades','N'),('mean_pct','Средняя,%'),('sum_pct','Сумма,%'),('dd_pct','DD,п.п.')]),
        'Здесь нет наливов «Тишины»: это отсутствие наблюдений, а не доказательство нулевого риска. У ORB и всех его ценовых изменений недавний средний результат отрицателен. «Защитный рубеж» и «Часовой спринт» уменьшили потери, но не превратили этот участок в прибыльный. «Восход за полчаса» хорош на12сделках недавнего участка: при блоке20 Holm только внутри этого источника даёт p≈0.030. После учёта всех текущих источников/блоков значимость не сохраняется; длинная история также намного хуже baseline. Выбирать его только по этому отрезку нельзя. В CSV отдельно сохранены обе поправки: p_holm по source/block и p_holm_all_comparisons по всем парным тестам.',
        '## Какао: отдельная проверка длинной причинной склейки',
        mdtable(causal,[('name','Название'),('trades','N'),('mean_pct','Средняя,%'),('sharpe','Sharpe'),('dd_pct','DD,п.п.')]),
        '## Настоящее наблюдение новых правил',
        f'Отдельный read-only сервис запущен {status["observer_started"]}; экспорт содержит наблюдения по {status["exported_through"]} (времяISO — UTC; Москва+3часа). Получено {status["snapshot_rows"]} snapshots, {status["polls"]} опросов, {status["closed_paper_trades"]} закрытых виртуальных сделок и {status["open_paper_positions"]} открытых позиций. 9ноября ещё не закончено; открытые сделки в закрытый PnL не включены.',
        mdtable(fw,[('name','Название'),('entries','Входов'),('closed','Закрыто'),('open','Открыто'),('mean_pct','Средняя,%'),('sum_pct','Закрытая сумма,%'),('pairs','Вирт.пар')]),
        'Виртуальные рыночные входы/выходы используют доступную сторону BBO; лимитные наполнения — гипотеза прохода котировки через уровень на2тика, **не реальные сделки и не точная очередь**. Запросов на размещение заявок нет; токен остаётся read-only. Сервис не восстанавливает пропущенные входы после запуска. Новостные версии блокируются при неизвестном PIT-календаре, сигнальные mid-версии ожидают историю mid-якорей. По «Тишине», её стаканному фильтру и quote-варианту появились виртуальные пары, но закрытых сделок пока нет.',
        'Forward-summary не используется для выбора победителя по нескольким сделкам; Sharpe на таком объёме не выводится. Возраст котировок, пропуски, спреды и 1/5/15мин markout сохранены в forward_quote_quality.csv и forward_markouts.csv.',
        'Серверный наблюдатель использует фиксированные CCX6/KCX6/OJF7. Автоматический ролл пока не реализован; перед их экспирацией требуется отдельная версия. Работа после экспирации не обещается. Подробнее: ../../deploy/RESEARCH_VARIANTS_2026-11-09.md. Новые mid-бары начали сохраняться9ноября; прежние snapshots остаются доступными отдельно, но не выданы за уже прогретую mid-историю.',
        '## Вывод по каждому изменению',
        '- **Призма ночи:** исключение утреннего движения не улучшило гибрид; недавний результат отрицателен. Самостоятельный ночной компонент не приоритет.',
        '- **Утренний луч:** в длинной истории уступает гибриду по Sharpe и средней сделке; полезен как контроль вклада утреннего движения, но не доказанная замена.',
        '- **Вечерний маяк:** длинная доходность/Sharpe ниже вечернего baseline, DD меньше; недавние7сделок лучше baseline. Оставить в наблюдении, не объявлять улучшением.',
        '- **Восход за час/полчаса:** оба существенно слабее раннего какао на длинной истории; сильный недавний полчаса не компенсирует нестабильность.',
        '- **Тихая гавань:** меньшая длинная просадка и чуть лучший Sharpe при значительно меньшем доходе; в недавней реконструкции убыток. Кандидат для проверки сокращения риска, а не усиления alpha.',
        '- **Песочные часы:** доход ниже исходной «Тишины», устойчивого выигрыша не найдено.',
        '- **Пульс пробоя:** выше средняя выбранной сделки и меньше DD в длинной истории, но меньше сделок/годового дохода; недавний результат отрицателен. Фильтр риска/участия, не доказанный новый лидер.',
        '- **Защитный рубеж:** уменьшает потери на недавнем отрезке; длинный доход и Sharpe ниже ORB baseline. Стоп исполнен с учётом гэпа, точная цена не гарантируется.',
        '- **Часовой спринт:** заметно сокращает длинный DD ценой дохода; недавний участок тоже убыточный. Самый понятный опыт по сокращению времени риска.',
        '- **Сито ликвидности / Чистая цена / новостные фильтры:** реализация и проверки есть, доказательства улучшения дохода пока нет из-за объёма или отсутствия нужных наблюдений.',
        '## Денежный размер и два счёта',
        'cash_risk.csv сравнивает один контракт и целочисленный риск-лимит при5000руб на актив. При резерве40%, риске1%от5000=50руб и стресс-движении минимум3%номинала лимит запретил все3775входов в совокупности источников/моделей (источники перекрываются, это не3775независимых сделок). Это показывает конфликт маленького капитала и такого риск-бюджета; плечо не устраняет денежный убыток. Не увеличивал разрешённый риск ради красивого числа контрактов.',
        'Рублёвый replay использует фиксированные справочные point_value/ГО; это сценарий, не воспроизведение реальной исторической вариационной маржи. Полной истории ГО, курсов пересчёта и margin calls нет. Нет оптимизации весов двух аккаунтов. Для каждого актива максимум один контракт на счёт; при фактической реализации двух счётов общий риск одного актива нужно суммировать. Результат этого отчёта не меняет торговые настройки исходных сервисов.',
        '## Все гипотезы и оставшиеся ограничения',mdtable(pd.DataFrame(coverage),[('hypothesis','ID'),('status','Статус'),('work','Выполнено'),('limitation','Ограничение')]),
        'Длинная история уже просматривалась ранее. Хронологические срезы и CSCV здесь диагностические, их нельзя назвать новой независимой валидацией. Holm и current-family max-statistic учитывают текущие попытки; неизвестный полный старый поиск ими не исправлен. Ни полный DSR, ни полный PBO проекта не заявлены.',
        'Обычные ICE-часы подтверждены [официальной таблицей ICE](https://www.ice.com/publicdocs/futures_us/ICE_Futures_US_Regular_Trading_Hours.pdf). Праздники/исключения требуют отдельных notices; отсутствующие котировки праздником не считаются. [USDA отмечает, что даты публикаций могут меняться](https://sb.nass.usda.gov/Publications/Reports_By_Date/index.php); найденный сегодня календарь не получает вымышленную историческую дату доступности.',
        'Методика защиты от перебора: [DSR, Bailey/Lopez de Prado](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf), [PBO](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf), [stationary bootstrap, Politis/Romano](https://doi.org/10.1080/01621459.1994.10476870). Развёрнутый прежний список литературы: ../strategy_ideas_review_2026-11-05/reading_list.md.',
        '## Воспроизведение и файлы',
        '`py -m unittest discover -s tests`\n\n`py reports/run_variant_experiments.py ingest`\n\n`py reports/run_variant_experiments.py evaluate`\n\n`py reports/run_variant_experiments.py synthetic`\n\n`py reports/finish_variant_analysis.py`',
        'Основные файлы: comparison.csv; metrics.csv; trades/; execution_stress.csv; pnl_bootstrap.csv; price_scenarios.csv; price_paths.csv; paired_improvements.csv; missing_exit_sensitivity.csv; current_family_cscv.csv; current_family_null.csv; cash_risk.csv; correlations.csv; forward_summary.csv; forward_closed_trades.csv; forward_open_positions.csv; forward_markouts.csv; hypothesis_coverage.csv; protocol.json; protocol_amendment.json; manifest.csv. HTML-таблица включает все25версий и отдельные таблицы источников.']
    continuation=OUT.parent/'continuation_2026-11-09/report_ru.md'
    if continuation.exists():lines.insert(1,'Продолжение с денежными/стаканными/новостными проверками и обновлением наблюдателя: [полный анализ9ноября](../continuation_2026-11-09/report_ru.md), [новая таблица](../continuation_2026-11-09/table.html). Цифры текущего файла относятся к сохранённому исходному срезу.')
    (OUT/'report_ru.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    # One self-contained sortable/searchable view of every rule and its evidence.
    display=reg.merge(allhist.drop(columns=['name','asset']),on='key',how='left').merge(pd.DataFrame(evidence)[['key','verdict']],on='key')
    tables=[('Все25версий: длинная история или причина ожидания',display),('Недавняя реконструкция',recent),('Причинная история какао',causal),('Настоящий короткий форвард',fw),('Парное сравнение улучшений, блок20',paired[paired.block.eq(20)]),('Синтетические цены:24пути на126дней',price),('Состояние всех13гипотез',pd.DataFrame(coverage))]
    body=''.join('<h2>'+html.escape(title)+'</h2>'+df.to_html(index=False,float_format=lambda x:f'{x:.3f}',na_rep='—',border=0) for title,df in tables)
    (OUT/'table.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Новые стратегии — проверка гипотез</title><style>body{font:15px system-ui;margin:24px;background:#10151b;color:#e4eaf0}a{color:#81caff}h2{margin-top:40px}input{padding:10px;width:420px}table{border-collapse:collapse;display:block;overflow:auto;max-height:680px}th,td{padding:8px;border-bottom:1px solid #35404e;white-space:nowrap}th{position:sticky;top:0;background:#263345;cursor:pointer}tr:nth-child(even){background:#19222c}</style><h1>25 версий · 13 гипотез · 9 ноября 2026</h1><p>Статистически доказанного улучшения пока нет. История, реконструкция и наблюдавшийся виртуальный форвард разделены. Проценты относятся к номиналу, а не к депозиту.</p><p><a href="report_ru.md">Полный отчёт</a> · <a href="comparison.csv">Сравнение CSV</a></p><input id="q" placeholder="Фильтр по названию, активу или гипотезе">'''+body+'''<script>document.querySelector('#q').oninput=e=>document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase()));document.querySelectorAll('th').forEach(th=>th.onclick=()=>{let t=th.closest('table'),b=t.tBodies[0],i=th.cellIndex,d=th.dataset.dir==='1'?-1:1;th.dataset.dir=d;[...b.rows].sort((a,c)=>{let x=a.cells[i].textContent,y=c.cells[i].textContent,n=Number(x),m=Number(y);return d*(isFinite(n)&&isFinite(m)?n-m:x.localeCompare(y,'ru'))}).forEach(r=>b.appendChild(r))});</script></html>''',encoding='utf8')

def manifest():
    paths=list(OUT.glob('*.csv'))+list(OUT.glob('*.json'))+list(OUT.glob('*.md'))+list(OUT.glob('*.html'))+list((OUT/'trades').glob('*.csv'))
    paths += [ROOT/p for p in ['src/research_variants.py','src/research_forward.py','src/session_clock.py','scripts/research_forward_variants.py','reports/run_variant_experiments.py','reports/finish_variant_analysis.py']]
    paths += list(OUT.glob('*.parquet'))
    paths += [ROOT/f'data/cache/{asset}_m1_front_ext.parquet' for asset in SPECS]
    paths += list((ROOT/'tests').glob('test_research*.py'))
    rows=[]
    for p in paths:
        if p.name=='manifest.csv':continue
        rows.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    dump(pd.DataFrame(rows),'manifest.csv')

if __name__=='__main__':
    forward();search_diagnostics();component_audit();report();manifest();print('report complete',OUT)
