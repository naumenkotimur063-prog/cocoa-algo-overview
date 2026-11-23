"""Additional evidence: observed BBO, news attribution, FX and intraday cash risk."""
from pathlib import Path
import sys,json,hashlib,html,re,xml.etree.ElementTree as ET
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.research_variants import RULES,BASES,fresh_book_gate
from src.session_clock import leader_window,CalendarUnavailable
from src.specs import SPECS
from reports.finish_variant_analysis import mdtable

OLD=ROOT/'reports/variant_experiments_2026-11-05';OUT=ROOT/'reports/continuation_2026-11-09'
OBS=OUT/'observations/data/research_variants/forward'

def dump(df,name):df.to_csv(OUT/name,index=False,encoding='utf-8-sig')

def observed():
    # Reuse audited aggregation, writing this export into a new dated report.
    import reports.finish_variant_analysis as F
    oldout,oldobs,olddump=F.OUT,F.OBS,F.dump;F.OUT,F.OBS,F.dump=OUT,OBS,dump
    try:F.forward()
    finally:F.OUT,F.OBS,F.dump=oldout,oldobs,olddump
    snaps=[]
    for p in sorted(OBS.glob('snapshots_*.jsonl')):
        with p.open(encoding='utf8') as f:
            for line in f:
                try:j=json.loads(line)
                except json.JSONDecodeError:continue
                if j['asset']!='ORANGE':continue
                now=pd.Timestamp(j['known_at']);local=now.tz_convert('Europe/Moscow');m=local.hour*60+local.minute
                op,_=leader_window('ORANGE',local.date());end=1410 if local.weekday()>=5 else op-60
                if not 540<=m<end:continue
                q=dict(j['quote'],tick=.001);age=(now-pd.Timestamp(q['timestamp'])).total_seconds()
                fresh=0<=age<=60 and 0<q['bid']<q['ask'];spread=(q['ask']-q['bid'])/.001
                snaps.append(dict(known_at=now,day=str(local.date()),minute=m,fresh=fresh,gate=fresh_book_gate(q,j['book'],now),spread_ticks=spread,mid=(q['bid']+q['ask'])/2,last=q['last'],age_s=age))
    s=pd.DataFrame(snaps);dump(s,'orange_quiet_window_quotes.csv')
    rows=[]
    for day,g in s.groupby('day'):
        # Fixed posting grid: first fresh snapshot in each five-minute posting minute.
        slots=g[g.fresh&(g.minute%5==0)].sort_values('known_at').drop_duplicates('minute')
        rows.append(dict(day=day,window_snapshots=len(g),fresh_snapshots=int(g.fresh.sum()),fresh_pct=100*g.fresh.mean(),candidate_slots=len(slots),book_pass_slots=int(slots.gate.sum()),book_reject_slots=int((~slots.gate).sum()),median_spread_ticks=g.loc[g.fresh,'spread_ticks'].median(),median_last_mid_gap_ticks=((g.loc[g.fresh,'last']-g.loc[g.fresh,'mid']).abs()/.001).median()))
    dump(pd.DataFrame(rows),'book_filter_opportunities.csv')
    ev=pd.read_json(OBS/'events.jsonl',lines=True,convert_dates=False)
    pairs=ev[ev.kind.eq('paper_pair')].copy();pairs['day']=pd.to_datetime(pairs.known_at,utc=True).dt.tz_convert('Europe/Moscow').dt.strftime('%Y-%m-%d')
    pairrows=[]
    for (day,key),g in pairs.groupby(['day','key']):pairrows.append(dict(day=day,key=key,pairs=len(g),mean_anchor=g.anchor.mean(),mean_width_pct=((g['sell']/g['buy']-1)*100).mean()))
    dump(pd.DataFrame(pairrows),'actual_paper_pairs.csv')
    # Do not conflate rejected virtual placements with profitable avoided fills.

def currency_and_cash():
    root=ET.fromstring((OUT/'currency.raw').read_bytes())
    fx=pd.DataFrame([dict(date=pd.to_datetime(x.attrib['Date'],dayfirst=True),usd_rub=float(x.findtext('Value').replace(',','.'))/float(x.findtext('Nominal'))) for x in root.findall('Record')]).sort_values('date')
    fx=fx.set_index('date').reindex(pd.date_range('2024-09-01','2026-11-09')).ffill();fx.index.name='date';dump(fx.reset_index(),'cbr_fx_daily.csv')
    summaries=[];details=[];barscache={}
    for source in ['archive_front','recent_causal','history_causal']:
        for asset in ['COFFEE','COCOA','ORANGE']:
            path=OLD/f'trades/{asset}_{source}.csv'
            if not path.exists():continue
            t=pd.read_csv(path)
            if source=='archive_front':bp=ROOT/f'data/cache/{asset}_m1_front_ext.parquet'
            else:bp=OLD/f'{asset}_{"recent_causal" if source=="recent_causal" else "history_causal"}.parquet'
            b=pd.read_parquet(bp);b['date']=b.begin.dt.strftime('%Y-%m-%d');grouped={d:g for d,g in b.groupby('date')}
            for _,v in t[t.status.eq('closed')].iterrows():
                day=pd.Timestamp(v.date);rate=float(fx.loc[day,'usd_rub']);pv=10 if asset=='COCOA' else rate*(10 if asset=='COFFEE' else 100)
                net=v.net/100*v.entry*pv;static=v.net/100*v.entry*SPECS[asset].point_value
                start=day+pd.Timedelta(minutes=int(v.entry_min));end=day+pd.Timedelta(minutes=int(v.exit_min))
                g=grouped.get(v.date,pd.DataFrame());mae=mfe=np.nan
                if len(g):
                    g=g[(g.secid==v.secid)&(g.begin>=start)&(g.begin<=end)]
                    good=(g.low>0)&(g.high>=g[['open','close','low']].max(axis=1))&(g.low<=g[['open','close']].min(axis=1))
                    g=g[good]
                    if len(g):
                        adverse=g.low.min() if v.side>0 else g.high.max();favorable=g.high.max() if v.side>0 else g.low.min()
                        fee=(v.commission_pct if np.isfinite(v.commission_pct) else .084)/100*v.entry*pv
                        mae=min(0,float(v.side*(adverse-v.entry)*pv-fee));mfe=max(0,float(v.side*(favorable-v.entry)*pv-fee))
                details.append(dict(key=v.key,asset=asset,source=source,date=v.date,entry_min=v.entry_min,exit_min=v.exit_min,secid=v.secid,side=v.side,entry=v.entry,exit=v.exit,net_pct=v.net,fx_reference=rate,point_value_reference=pv,pnl_cbr_rub=net,pnl_old_static_rub=static,mae_ohlc_rub=mae,mfe_ohlc_rub=mfe,mae_scope='full entry/exit bar included; intrabar order unknown, conservative excursion proxy'))
    detail=pd.DataFrame(details);dump(detail,'cash_trades_fx_and_excursions.csv')
    for (source,key),g in detail.groupby(['source','key']):
        ds=g.groupby('date').pnl_cbr_rub.sum();eq=np.r_[0,ds.cumsum().to_numpy()]
        summaries.append(dict(source=source,key=key,trades=len(g),sum_rub=g.pnl_cbr_rub.sum(),mean_rub=g.pnl_cbr_rub.mean(),worst_closed_rub=g.pnl_cbr_rub.min(),best_closed_rub=g.pnl_cbr_rub.max(),realized_dd_rub=(eq-np.maximum.accumulate(eq)).min(),worst_mae_proxy_rub=g.mae_ohlc_rub.min(),max_mfe_proxy_rub=g.mfe_ohlc_rub.max(),old_static_sum_rub=g.pnl_old_static_rub.sum(),fx_delta_rub=g.pnl_cbr_rub.sum()-g.pnl_old_static_rub.sum(),mae_missing=int(g.mae_ohlc_rub.isna().sum())))
    dump(pd.DataFrame(summaries),'cash_summary.csv')
    params=json.loads((OUT/'current_broker_margin.json').read_text());current=pd.read_csv(OUT/'current_contracts.csv');capacity=[];margin={}
    for asset,symbol in [('COCOA','CCX6'),('COFFEE','KCX6'),('ORANGE','OJF7')]:
        m=next(x for x in params['contracts'] if x['symbol']==symbol+'@RTSX');v=current[current.SECID==symbol].iloc[0];margin[asset]=max(m['buy_margin_rub'],m['sell_margin_rub'])
        capacity.append(dict(asset=asset,symbol=symbol,known_at=params['known_at'],last_trade_date=v.LASTTRADEDATE,buy_margin_rub=m['buy_margin_rub'],sell_margin_rub=m['sell_margin_rub'],either_side_margin_rub=margin[asset],point_value_current=v.STEPPRICE/v.MINSTEP,max_qty_margin_only=int(5000//margin[asset]),qty_with_40pct_reserve=int(3000//margin[asset]),exchange_margin_rub=v.INITIALMARGIN))
    dump(pd.DataFrame(capacity),'current_capacity.csv')
    portfolios=[];dailyrows=[]
    allocation={'account1':['cf_hybrid','cc_early','oj_quiet'],'account2':['cf_evening','cc_regular','oj_orb']}
    for source,lo,hi in [('archive_front','2025-06-10','2026-09-17'),('recent_causal','2026-09-21','2026-11-04')]:
        for account,keys in allocation.items():
            g=detail[detail.source.eq(source)&detail.key.isin(keys)&detail.date.between(lo,hi)].copy()
            if g.empty:continue
            idx=pd.date_range(lo,hi).strftime('%Y-%m-%d');daily=g.groupby('date').pnl_cbr_rub.sum().reindex(idx,fill_value=0)
            equity=15000+daily.cumsum();prior=equity-daily
            # Sum of worst complete-trade excursions for the day is a deliberately
            # pessimistic lower envelope; minima are not necessarily simultaneous.
            excursions=g.groupby('date').mae_ohlc_rub.sum().reindex(idx,fill_value=0)
            for factor in [1.,1.5,2.]:
                go=sum(margin.values())*factor
                lower=prior+excursions
                portfolios.append(dict(account=account,source=source,contracts_each=1,capital_rub=15000,go_scenario_multiplier=factor,go_all_three_rub=go,pnl_rub=daily.sum(),return_on_15000_pct=daily.sum()/15000*100,realized_dd_rub=(np.r_[15000,equity]-np.maximum.accumulate(np.r_[15000,equity])).min(),min_conservative_cash_minus_go_rub=(lower-go).min(),days_lower_envelope_below_go=int((lower<go).sum()),limitation='current broker margin stress, CBR FX proxy; simultaneous position margin reserved even on inactive days; MAE minima may not coincide'))
            for d in idx:dailyrows.append(dict(account=account,source=source,date=d,realized_pnl_rub=daily.loc[d],equity_rub=equity.loc[d],intraday_lower_envelope_rub=(prior+excursions).loc[d]))
    dump(pd.DataFrame(portfolios),'two_accounts_risk_scenarios.csv');dump(pd.DataFrame(dailyrows),'two_accounts_daily.csv')

def news():
    url='https://www.nass.usda.gov/data-and-statistics/calendar/release-calendar.ics'
    status={}
    try:
        r=requests.get(url,timeout=20);r.raise_for_status();(OUT/'usda_current.ics').write_bytes(r.content);status=dict(url=url,received_at=datetime.now(timezone.utc).isoformat(),bytes=len(r.content),is_ical='BEGIN:VCALENDAR' in r.text)
    except Exception as exc:status=dict(url=url,error_type=type(exc).__name__)
    # Dates from the current official report list, NOT an archived PIT calendar.
    crop=['2026-01-12','2026-02-10','2026-03-10','2026-04-09','2026-05-12','2026-06-11','2026-07-10','2026-08-12','2026-09-11','2026-10-09','2026-11-10','2026-12-10']
    known=datetime.now(timezone.utc).isoformat();rows=[]
    for day in crop:
        t=pd.Timestamp(day+' 12:00',tz='America/New_York').tz_convert('Europe/Moscow')
        rows.append(dict(day=day,time_msk=t.isoformat(),known_at=known,title='USDA Crop Production',source='https://www.nass.usda.gov/publications/reports-by-release-day',scope='retrospective tags before known_at; not historic PIT'))
    # Annual Citrus Fruits is separately tagged by date only; no invented time.
    rows.append(dict(day='2026-08-27',time_msk=None,known_at=known,title='USDA Citrus Fruits',source='https://www.nass.usda.gov/publications/reports-by-release-day',scope='date only; no intraday blackout claimed'))
    events=pd.DataFrame(rows);dump(events,'news_calendar_observed_now.csv');(OUT/'news_fetch_status.json').write_text(json.dumps(status,indent=2),encoding='utf8')
    summary=[];labelled=[]
    for source in ['archive_front','recent_causal']:
        t=pd.read_csv(OLD/f'trades/ORANGE_{source}.csv');t=t[t.date>='2026-01-01'].copy()
        t['event_day']=t.date.isin(events.day)
        t['entry_blackout_oracle']=False;t['holding_over_release']=False
        for day,e in events.groupby('day'):
            z=e[e.time_msk.notna()]
            if not len(z):continue
            et=pd.Timestamp(z.iloc[0].time_msk);minute=et.hour*60+et.minute
            mask=t.date.eq(day);t.loc[mask,'entry_blackout_oracle']=(t.loc[mask,'entry_min']-minute).abs()<=60
            t.loc[mask,'holding_over_release']=(t.loc[mask,'entry_min']<=minute)&(t.loc[mask,'exit_min']>=minute)
        t['source']=source;labelled.append(t)
        for key,g in t.groupby('key'):
            for label,v in [('event_days',g[g.event_day]),('other_days',g[~g.event_day]),('entry_blackout_oracle_kept',g[~g.entry_blackout_oracle]),('unfiltered',g)]:
                summary.append(dict(source=source,key=key,subset=label,trades=len(v),mean_pct=v.net.mean(),sum_pct=v.net.sum(),entry_blackout_count=int(g.entry_blackout_oracle.sum()),holding_over_release_count=int(g.holding_over_release.sum()),limitation='ex-post event attribution, current revised calendar; not a causal strategy backtest'))
    dump(pd.DataFrame(summary),'news_attribution.csv');dump(pd.concat(labelled,ignore_index=True),'news_labelled_trades.csv')

def gaps():
    rows=[]
    for asset in SPECS:
        b=pd.read_parquet(OLD/f'{asset}_recent_causal.parquet');days=set(b.begin.dt.strftime('%Y-%m-%d'))
        for d in pd.date_range('2026-09-21','2026-11-04'):
            if str(d.date()) not in days:rows.append(dict(asset=asset,date=str(d.date()),weekday=d.weekday(),reason='no bars for selected causal front; not automatically a holiday'))
    dump(pd.DataFrame(rows),'recent_missing_calendar_days.csv')

def report():
    m=pd.read_csv(OLD/'metrics.csv');hist=m[m.source.eq('archive_front')&m.period.eq('all')];recent=m[m.source.eq('recent_causal')&m.period.eq('all')]
    fw=pd.read_csv(OUT/'forward_summary.csv');cash=pd.read_csv(OUT/'cash_summary.csv');port=pd.read_csv(OUT/'two_accounts_risk_scenarios.csv');book=pd.read_csv(OUT/'book_filter_opportunities.csv');capacity=pd.read_csv(OUT/'current_capacity.csv');news=pd.read_csv(OUT/'news_attribution.csv');price=pd.read_csv(OLD/'price_scenarios.csv');paired=pd.read_csv(OLD/'paired_improvements.csv');status=json.loads((OUT/'forward_status.json').read_text())
    combined=hist[['key','name','asset','trades','mean_pct','annual_pct','sharpe','dd_pct','sum_pct','es05_pct','pf','worst_pct','best_pct']].merge(recent[['key','trades','mean_pct','sum_pct']],on='key',suffixes=('','_recent')).merge(fw[['key','closed','open','mean_pct','sum_pct']],on='key',suffixes=('','_observed'))
    dump(combined,'full_comparison.csv')
    coverage=pd.read_csv(OLD/'hypothesis_coverage.csv')
    updates={
      'Q0':('forward collecting','Собственные mid-бары сохраняются автоматически; данных для20+дней сигнального прогрева пока недостаточно.'),
      'R0':('FX/MAE/current-GO scenarios tested','Добавлены дневной CBR FX, MAE/MFE, свежие брокерские ГО и два счёта; точный clearing FX и историческое брокерское ГО не восстановлены.'),
      'T1':('posting opportunities measured','Измерены свежесть BBO и прохождение фильтра в рабочих окнах; виртуальных наливов пока нет, условный markout исполнения не оценён.'),
      'N0':('retrospective attribution + scoped prospective feed','Разметка плановых USDA; новый N0_USDA_scheduled_only_v1 стартовал9ноября, PIT known_at сохраняется; исторической PIT-ленты и покрытия погоды/Бразилии нет.')}
    coverage['continuation_evidence']='Исходная проверка сохранена; см. основной отчёт.'
    for key,(s,note) in updates.items():coverage.loc[coverage.hypothesis.eq(key),['status','continuation_evidence']]=[s,note]
    dump(coverage,'hypothesis_coverage.csv')
    worst=price.groupby('key').agg(worst_scenario_loss_frequency=('p_loss','max'),worst_scenario_dd_p05=('dd_p05','min')).reset_index()
    breakdown=pd.read_csv(OLD/'breakdowns.csv');periods=m[m.source.eq('archive_front')&m.period.isin(['before_2026','2026_H1','2026_H2'])]
    closed=pd.read_csv(OUT/'forward_closed_trades.csv')
    lines=['# Полный анализ выбранных стратегий и улучшений — 9 ноября 2026',
    '**Сейчас нет основания считать новые варианты устойчиво лучше исходных.** На длинной истории ни одно изменение не доказало рост среднего дохода после поправки на весь текущий набор парных сравнений. Часть изменений уменьшает риск ценой прибыли. У сокового ORB отрицательна недавняя реконструкция и первая наблюдавшаяся сделка; это относится и к его защитным вариантам. Для «Тишины» свежих наливов пока нет — её перспективность остаётся исторической гипотезой.',
    'Эта версия дополняет расчёты5–9ноября новыми проверками BBO, причин пропусков, новостной экспозиции, дневного валютного пересчёта, внутрисделочных неблагоприятных движений и двух счетов. Параметры ценовых стратегий не подбирались заново. Реестр содержит25версий:6исходных+19новых; у10новых ценовых правил есть свечные бэктесты, у оставшихся9 специфические ограничения данных. Ниже приведён полный доступный анализ, а не обещание завершённого многомесячного форварда.',
    '## Новое в этом продолжении',
    '- Проверены реальные snapshots в рабочем окне «Тишины», отдельно от ночных/внеоконных котировок. Посчитаны доступные моменты постановки, прохождение стаканного фильтра, реальные виртуальные пары и отсутствие наливов.',
    '- Денежный пересчёт использует дневной USD/RUB Банка России. Для кофе lot10фунтов, сока100фунтов, какао10кг. Это точнее постоянного коэффициента, но CBR не равен индикативному курсу клиринга MOEX: точная вариационная маржа всё ещё не восстановлена.',
    '- По каждой сделке посчитаны MAE/MFE по минутным high/low и текущие брокерские ГО по API. Сценарии двух счетов15000руб используют по одному контракту каждого актива и увеличение ГО×1/1.5/2.',
    '- Сделана разметка USDA Crop Production/Citrus Fruits и отдельный тест того, сколько входов отсёк бы часовой новостной фильтр и сколько позиций остаются открытыми во время публикации. Это разбор механизма; нынешний календарь не выдан за историческую информацию, известную заранее. После этого подготовлен ограниченный будущий форвард N0_USDA_scheduled_only_v1 для двух новостных версий, с отдельным временем начала и сохранением всех прежних событий.',
    '- Добавлен автоматический выбор контрактов до07:00МСК по объёму предыдущих3календарных дней и запасу2дня до последнего дня торгов. Открытые позиции и ожидающие пары закрепляют старый контракт. Просроченная/неизвестная спецификация блокирует новые виртуальные входы, выход из уже открытой позиции остаётся разрешён. Исправлена возможность позднего входа ORB после времени обязательного выхода.',
    '## Единицы и качество доказательств',
    'Средняя/сумма/годовая в таблицах стратегий — проценты **от номинала**, а не от депозита с плечом. DD — просадка накопленной суммы в процентных пунктах. Годовая=сумма×365/календарные дни; Sharpe по дневным суммам с нулевыми днями, sqrt365. Для короткого наблюдавшегося форварда годовая и Sharpe не вычисляются.',
    'Длинная история: кофе20.05.2025–17.09.2026, какао24.09.2024–17.09.2026, сок10.06.2025–20.09.2026. Она уже использовалась в прежнем поиске. Дополнительно какао пересчитано по отдельным контрактам с причинным выбором front. Кофе/сок длинной истории всё ещё используют архивную склейку. Недавняя реконструкция21.09–04.11 имеет отдельные контракты, но тоже создана задним числом. Только events.jsonl после запуска наблюдателя — наблюдавшийся бумажный форвард.',
    'Свечные исходные и новые правила сравниваются на одном движке. В старых отчётах использовалась иная модель исполнения/пропусков; их цифры напрямую не подменяют новые. Сделки без свежей свечи выхода сохранены со stale_last_proxy, а строгий режим отдельно показывает unresolved. У ORB71из316архивных выходов использовали такую условную цену. Полного исторического BBO и очереди нет. Все эти выходы нельзя назвать доказанно исполнимыми.',
    '## Все ценовые правила — длинная история',
    mdtable(hist,[('name','Стратегия'),('asset','Актив'),('trades','N'),('mean_pct','Средняя,%'),('annual_pct','Годовая,%'),('sharpe','Sharpe'),('sum_pct','Сумма,%'),('dd_pct','DD,п.п.'),('pf','PF'),('es05_pct','ES5%,%'),('worst_pct','Худшая,%'),('best_pct','Лучшая,%')]),
    '## Хронологическая устойчивость',
    mdtable(periods,[('name','Стратегия'),('period','Участок'),('trades','N'),('mean_pct','Средняя,%'),('sharpe','Sharpe'),('dd_pct','DD,п.п.')]),
    'Эти срезы характеризуют нестабильность на уже просмотренной истории; они не превращаются в независимый OOS. Отдельные месяцы/сезоны/направления и результат без5лучших сделок доступны в исходных breakdowns.csv и metrics.csv.',
    '## Недавние исходные контракты — отдельный исторический пересчёт',
    mdtable(recent,[('name','Стратегия'),('trades','N'),('mean_pct','Средняя,%'),('sum_pct','Сумма,%'),('dd_pct','DD,п.п.')]),
    'Пропуски выбранного контракта перечислены в recent_missing_calendar_days.csv и не объявлены праздниками. Отсутствие наливов Тишины означает отсутствие свежей оценки её дохода. Какао «Восход за полчаса» улучшает короткий участок, но ухудшает длинную историю. Локальный Holm для недавнего участка/блока20 даёт около0.030; после всех текущих сравнений значимости нет.',
    '## Накопленный наблюдавшийся форвард',
    f'Старт {status["observer_started"]}; срез {status["exported_through"]} UTC (Москва+3). {status["snapshot_rows"]}снимков, {status["closed_paper_trades"]}закрытых виртуальных сделок и {status["open_paper_positions"]}открытых. Текущий день неполный. Бумажные BBO-исполнения и условные лимитные проходы не являются брокерскими сделками.',
    mdtable(fw,[('name','Стратегия'),('entries','Входов'),('closed','Закрыто'),('open','Открыто'),('mean_pct','Средняя,%'),('sum_pct','Закрытая сумма,%'),('pairs','Пар')]),
    mdtable(closed,[('key','Правило'),('entry','Вход'),('exit','Выход'),('net_pct','Net,%'),('exit_delay_s','Задержка выхода,с')]),
    'Задержка выхода — фактическое ожидание допустимой котировки/опроса после дедлайна, а не гарантированное исполнение стопа. Никакие открытые позиции не записаны в закрытый результат. На таком числе сделок сравнение победителей неустойчиво.',
    '## Стаканный фильтр и свежая цена',
    mdtable(book,[('day','Дата'),('window_snapshots','Снимков в окне'),('fresh_pct','Свежих,%'),('candidate_slots','Слотов со свежей ценой'),('book_pass_slots','Прошли фильтр'),('book_reject_slots','Отклонены'),('median_spread_ticks','Медиана спреда,тик')]),
    'Слоты в этой таблице — потенциальные по расписанию, даже если стратегия уже занята ожиданием другой пары. Фактически выставленные виртуальные пары — actual_paper_pairs.csv. Фильтр T1 ограничивает спред/дисбаланс/глубину; отклонённая пара ещё не означает предотвращённую убыточную сделку. Без наливов нет оценки conditional markout и экономического выигрыша T1. Для Q0 сохраняются observed mid-бары; сигнальные версии ждут достаточную собственную историю, цены last не используются вместо mid в прогреве.',
    '## Новости: что удалось проверить',
    mdtable(news[news.subset.isin(['event_days','other_days'])],[('source','Источник'),('key','Правило'),('subset','Дни'),('trades','N'),('mean_pct','Средняя,%'),('holding_over_release_count','Позиций через релиз'),('entry_blackout_count','Входов ±60мин')]),
    'Главное ограничение простого часового фильтра: он может пропустить вход до запретного часа, хотя позиция останется открытой в момент релиза. Число таких позиций показано отдельно. «Тишина» заканчивает обычное утреннее окно до американского полуденного отчёта; фильтр USDA не объясняет её основной утренний риск. Погодные/бразильские/внеплановые события этим календарём не покрыты.',
    'Дата known_at в news_calendar_observed_now.csv — дата получения сейчас. Поэтому колонка entry_blackout_oracle_kept — только ретроспективный контрфактический разбор. Для N0 не заявлен причинный исторический бэктест. В наблюдателе9ноября включена отдельная область N0_USDA_scheduled_only_v1: только плановые Crop Production, Annual Summary и Citrus Fruits, запрет новых входов±60мин, отмена ожидающей пары в запретном окне, уже открытая позиция продолжает жить по исходным правилам. Данные обновляются ежедневно, возраст>36ч/неполный календарь блокирует новые входы. Полученный годовой ICS содержит493события, из них14соответствуют этой области. Время начала хранится отдельно; поздний запуск не восстанавливает старый ORB-вход. Это ограниченный проверяемый опыт, а не полное покрытие новостей. В экспортированном выше срезе закрытых сделок этой области ещё нет.',
    '## Рубли и внутрисделочный риск',
    mdtable(cash[cash.source.eq('archive_front')],[('key','Правило'),('trades','N'),('sum_rub','Сумма,руб/1контр'),('mean_rub','Средняя,руб'),('realized_dd_rub','DD закрытых,руб'),('worst_mae_proxy_rub','Худший MAE,руб'),('fx_delta_rub','Разница с постоянным FX,руб')]),
    'MAE учитывает весь бар входа/выхода: экстремум мог быть до входа или после выхода, поэтому это консервативная оценка по свечам. При отсутствии биржевых курсов на каждый клиринг CBR используется только как дневной валютный ориентир; точный денежный бэктест с вариационной маржой этим не доказан. Прямой запрос страницы исторических ставок NCC вернул HTTP403; ответ сохранён. Открытый ISS history не содержит столбца INITIALMARGIN. Текущее ГО поэтому не объявлено историческим.',
    '## Текущее ГО и первоначальные два счёта',
    mdtable(capacity,[('asset','Актив'),('symbol','Контракт'),('last_trade_date','Последний день'),('buy_margin_rub','ГО long,руб'),('sell_margin_rub','ГО short,руб'),('max_qty_margin_only','Макс.на5000толькоГО'),('qty_with_40pct_reserve','При резерве40%')]),
    'Текущие брокерские значения относятся к доступному аккаунту, их нельзя гарантировать для двух новых счетов. Биржевое INITIALMARGIN сохранено отдельно: оно не равно индивидуальному брокерскому ГО. Количество по ГО — предел размещения без учёта потерь/комиссии, не рекомендуемый размер позиции.',
    'В сценариях ниже счёт1: гибрид кофе+раннее какао+Тишина сок; счёт2: вечерний кофе+обычное какао+ORB сок. Ровно1контракт каждого актива;15000руб на счёт. Для сопоставимости старая история ограничена10.06.2025–17.09.2026.',
    mdtable(port,[('account','Счёт'),('source','История'),('go_scenario_multiplier','МножительГО'),('pnl_rub','ЗакрытыйPnL,руб'),('return_on_15000_pct','На15000,%'),('realized_dd_rub','DD,руб'),('go_all_three_rub','ГО3активов,руб'),('min_conservative_cash_minus_go_rub','Мин.остатокнадГО,руб'),('days_lower_envelope_below_go','ДнейнижеГО')]),
    'Это стресс-сценарий текущего ГО на прошлом пути цен, не история margin calls. Для нижней границы денег суммируются неблагоприятные движения сделок дня, хотя они могут не совпадать по времени; ГО всех3активов резервируется даже в дни без трёх одновременных позиций. Отрицательная граница показывает уязвимость сценария, положительная не гарантирует достаточности капитала при реальном исполнении.',
    '## Бутстрап и синтетические режимы',
    'Сохранены2000stationary-путей на365дней для блоков5/20 и трёх уровней дополнительных издержек. Синтетические цены:24пути×10режимов×3актива; каждый126дней после70дней прогрева, все сигналы пересчитаны. Всего3840результатов model×scenario×path. Это условные стресс-сценарии;24пути дают грубый шаг вероятности1/24 и не описывают редкие катастрофы точно.',
    mdtable(worst,[('key','Правило'),('worst_scenario_loss_frequency','Макс.доляубыточныхпутей'),('worst_scenario_dd_p05','ХудшийDDp05,п.п.')]),
    'Последняя таблица берёт худший из10режимов, в том числе случайные знаки/плохое исполнение. Эти частоты не являются оценкой вероятности убытка в реальном будущем. Полные таблицы — ../variant_experiments_2026-11-05/pnl_bootstrap.csv и price_scenarios.csv.',
    '## Оценка каждой идеи и практический вывод',
    '- **Гибрид и вечерний кофе:** сохраняют положительную длинную и недавнюю модельную доходность. Нет оснований заменять их только ради нового названия. Ночной компонент «Призма ночи» слабее; «Утренний луч» годится как контроль. **Вечерний маяк** снижает длинный DD и хорош на короткой реконструкции, но теряет длинный доход/Sharpe.',
    '- **Раннее и обычное какао:** на длинной причинной склейке остаются положительными. У раннего хуже недавний участок и выше длинный хвост. **Восход за час/полчаса** существенно хуже длинной базы. **Тихая гавань** снижает DD, но также доход и ухудшает недавний результат. Это опыт по риску, не доказанное улучшение alpha.',
    '- **Тишина сок1.5%:** исторически интересна, но преимущество зависит от наполнения лимитов и цены закрытия. У **Песочных часов** доход ниже исходного. У **Сита ликвидности** пока нет наливов, чтобы измерить экономический эффект. Отсутствие свежих убытков при отсутствии сделок не означает устойчивости.',
    '- **ORB сок:** длинная доходность высокая, но недавняя реконструкция убыточна; первая наблюдавшаяся сделка тоже отрицательная. **Пульс пробоя** отбирает более доходные старые сделки, но сокращает оборот и не спасает недавний участок. **Защитный рубеж** и **Часовой спринт** уменьшают часть потерь. Способность уменьшить убыток не доказывает положительное ожидание.',
    '- **Чистая цена:** нужна для проверки исполнимости сигнала, данные продолжают накапливаться. **Новостные версии:** начат ограниченный опыт с получаемым заранее календарём USDA; считать их проверенными пока нельзя. Погода, Бразилия и неожиданные новости остаются вне области этого опыта.',
    '**Мой вывод:** продолжать наблюдение исходных кофе и какао вместе с контрольными изменениями; для сока сейчас особенно важна проверка исполнения Тишины и причины ухудшения ORB. Этот анализ не даёт статистического основания объявить новую шестёрку лучшей и перевести её на реальные деньги. Пользовательская готовность терпеть потери не изменяет качество доказательств.',
    '## Что завершено и что зависит от будущих данных',
    'Завершены доступные свечные тесты10изменений, сценарные/статистические проверки, текущая оценка BBO и новостной экспозиции, денежные сценарии с дневным FX, обновление наблюдателя и автоматический ролл. Ожидают данных: длинный собственный форвард, достоверная очередь/реальные исполнения, историческая PIT-новостная лента, полный ряд брокерского ГО и клиринговых FX-коэффициентов. Ожидание рыночных наблюдений нельзя заменить повторением тестов на уже просмотренных данных.',
    mdtable(coverage,[('hypothesis','Гипотеза'),('status','Статус'),('continuation_evidence','Результат продолжения')]),
    'Обычные ICE-часы проверены; полный архив праздников/специальных сессий пока отсутствует. Переходные недели без проверенного notice блокируются. Полный старый перебор неизвестен: текущие Holm/CSCV/max-statistic не сертифицируют весь прежний поиск. Никакой реальной торговли не включено.',
    '## Источники и воспроизведение',
    '[MOEX: параметры ORANGE и лот100фунтов](https://www.moex.com/ru/fuchers-orange); [MOEX: параметры срочного рынка и валютный пересчёт](https://www.moex.com/ru/derivatives/parameters.aspx); [NCC: ставки риска](https://www.nationalclearingcentre.ru/rates/derivativesMarketRates); [USDA: календарь](https://www.nass.usda.gov/data-and-statistics/calendar/release-calendar); [USDA: даты по отчётам](https://www.nass.usda.gov/publications/reports-by-release-day); [Банк России: выгрузка динамикиUSD](https://www.cbr.ru/scripts/XML_dynamic.asp?date_req1=01/09/2024&date_req2=09/11/2026&VAL_NM_RQ=R01235). Исходные ответы сохранены рядом с отчётом. Свежие ГО получены через read-only Finam GetAssetParams без сохранения идентификаторов аккаунта.',
    '`py reports/continue_variant_analysis.py` — пересобрать дополнительный отчёт из сохранённых экспортов (новостной календарь обновляется запросом с новым known_at). `py -m unittest discover -s tests` — проверки кода. Исходные бэктесты: ../variant_experiments_2026-11-05/report_ru.md. Реестр и все основные расчёты сохранены; новые файлы подписаны manifest.csv.']
    text='\n\n'.join(lines)+'\n'
    text=re.sub(r'(?<=\d)(?=[А-Яа-я])|(?<=[А-Яа-я])(?=\d)',' ',text)
    (OUT/'report_ru.md').write_text(text,encoding='utf8')
    reg=pd.read_csv(OLD/'strategy_registry.csv');allrules=reg[['key','name','asset','hypothesis','parent']].merge(combined.drop(columns=['name','asset']),on='key',how='left')
    allrules['evidence']=allrules.key.map(lambda k:'История + реконструкция + наблюдение' if k in set(hist.key) else 'Накопление BBO; исторический эффект не измерен')
    allrules.loc[allrules.hypothesis.eq('N0'),'evidence']='Только ограниченный будущий USDA-опыт; исторический PIT эффект не измерен'
    dump(allrules,'all25_evidence.csv')
    panels=[('Все25версий — история, реконструкция и наблюдение',allrules),('Наблюдавшийся форвард',fw),('Дневные возможности стаканного фильтра',book),('Деньги:дневнойFX и MAE',cash),('Двасчёта:сценарииГО',port),('Новости:атрибуция,неPIT-бэктест',news),('Хронологическиеучастки',periods)]
    body=''.join('<h2>'+html.escape(title)+'</h2>'+df.to_html(index=False,float_format=lambda x:f'{x:.3f}',na_rep='—',border=0) for title,df in panels)
    (OUT/'table.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Полный анализ стратегий — продолжение</title><style>body{font:15px system-ui;background:#101820;color:#e7eff5;margin:24px}a{color:#8ed4ff}table{display:block;max-height:650px;overflow:auto;border-collapse:collapse}td,th{padding:8px;white-space:nowrap;border-bottom:1px solid #35404e}th{position:sticky;top:0;background:#263345;cursor:pointer}input{padding:12px;width:400px}h2{margin-top:36px}</style><h1>Стратегии и улучшения · полный анализ · 9 ноября</h1><p>25версий. История, виртуальный форвард и денежные сценарии имеют разные ограничения. Новое преимущество не доказано.</p><p><a href="report_ru.md">Полный отчёт</a> · <a href="full_comparison.csv">СравнениеCSV</a></p><input id="q" placeholder="Найти название, актив или ID">'''+body+'''<script>document.querySelector('#q').oninput=e=>document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase()));document.querySelectorAll('th').forEach(th=>th.onclick=()=>{let t=th.closest('table'),b=t.tBodies[0],i=th.cellIndex,d=th.dataset.dir==='1'?-1:1;th.dataset.dir=d;[...b.rows].sort((a,c)=>{let x=a.cells[i].textContent,y=c.cells[i].textContent,n=Number(x),m=Number(y);return d*(isFinite(n)&&isFinite(m)?n-m:x.localeCompare(y,'ru'))}).forEach(r=>b.appendChild(r))});</script></html>''',encoding='utf8')
    paths=list(OUT.glob('*.csv'))+list(OUT.glob('*.json'))+list(OUT.glob('*.raw'))+list(OUT.glob('*.ics'))+[OUT/'report_ru.md',OUT/'table.html',Path(__file__)]
    paths += [ROOT/p for p in ['src/research_contracts.py','src/research_news.py','src/research_forward.py','scripts/research_forward_variants.py','tests/test_research_contracts.py','tests/test_research_news.py']]
    dump(pd.DataFrame([dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths if p.name!='manifest.csv']),'manifest.csv')

if __name__=='__main__':
    observed();currency_and_cash();news();gaps();report();print('complete',OUT)
