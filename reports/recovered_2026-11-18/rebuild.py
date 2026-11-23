"""Separate historical reconstruction of the outage; never overwrites live journals."""
from pathlib import Path
import sys,json,hashlib,html
from datetime import date,timedelta
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.research_variants import RULES,replay,normalize,registry_hash
from src.specs import OBSERVED_SIDE_PCT
OUT=Path(__file__).resolve().parent;RAW=OUT/'raw'
START=pd.Timestamp('2026-11-11');END=pd.Timestamp('2026-11-18')
META=ROOT/'reports/status_2026-11-18/raw/contracts_latest.json'
meta=json.loads(META.read_text())
expiry={x['SECID']:date.fromisoformat(x['LASTTRADEDATE']) for x in meta['securities']}
frames=[];coverage=[]
def value(x):return float(x['value']) if isinstance(x,dict) else float(x)
for p in sorted(RAW.glob('*_2026-*.json')):
    j=json.loads(p.read_text());rows=[]
    for r in j['bars']:
        t=pd.Timestamp(r['timestamp']).tz_convert('Europe/Moscow').tz_localize(None)
        if str(t.date())!=j['day']:continue
        rows.append(dict(secid=j['symbol'],begin=t,**{k:value(r[k]) for k in ['open','high','low','close','volume']}))
    coverage.append(dict(symbol=j['symbol'],day=j['day'],rows=len(rows),retrieved_at=j['retrieved_at']))
    if rows:frames.append(pd.DataFrame(rows))
bars=pd.concat(frames,ignore_index=True)
assert not bars.duplicated(['secid','begin']).any()
valid=(bars.low>0)&(bars.high>=bars[['open','close','low']].max(axis=1))&(bars.low<=bars[['open','close']].min(axis=1))&(bars.volume>=0)
bars[~valid].to_csv(OUT/'excluded_bars.csv',index=False)
bars=bars[valid].copy();bars['day']=bars.begin.dt.normalize()
bars.to_parquet(OUT/'contracts.parquet',index=False)
pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
alltrades=[];allaudit=[];selection=[];joined={}
for asset,prefix,original in [('COCOA','CC','CCX6'),('COFFEE','KC','KCX6'),('ORANGE','OJ','OJF7')]:
    raw=bars[bars.secid.str.startswith(prefix)]
    warm=pd.read_parquet(RAW/f'{asset}_warmup.parquet')
    warm['secid']=warm.secid.str.replace('@RTSX','',regex=False)
    warm=warm[warm.begin<START]
    ok=(warm.low>0)&(warm.high>=warm[['open','close','low']].max(axis=1))&(warm.low<=warm[['open','close']].min(axis=1))&(warm.volume>=0)
    warm[~ok].to_csv(OUT/f'excluded_warmup_{asset}.csv',index=False);warm=warm[ok]
    for scenario in ['policy_roll','frozen_contract']:
        selected=[];current=original
        for day in pd.date_range(START,END-pd.Timedelta(days=1)):
            prior=raw[(raw.day<day)&(raw.day>=day-pd.Timedelta(days=3))]
            volumes=prior.groupby('secid').volume.sum()
            eligible=[s for s in volumes.index if expiry[s]>day.date()+timedelta(days=2) and volumes[s]>0]
            if scenario=='policy_roll' and day>START and eligible:
                current=sorted(eligible,key=lambda s:(-volumes[s],expiry[s],s))[0]
            b=raw[(raw.day==day)&raw.secid.eq(current)].copy()
            selection.append(dict(asset=asset,scenario=scenario,day=str(day.date()),symbol=current,bars=len(b),prior_volume=float(volumes.get(current,0)),expiry=str(expiry[current]),entry_expiry_allowed=expiry[current]>day.date()+timedelta(days=2)))
            selected.append(b)
        b=normalize(pd.concat([warm,*selected],ignore_index=True))
        joined[asset,scenario]=b
        b.to_parquet(OUT/f'{asset}_{scenario}.parquet',index=False)
        for strict in [False,True]:
            t,a=replay(b,asset,strict_exit=strict)
            t=t[(t.date>='2026-11-11')&(t.date<='2026-11-17')].copy()
            # Model expires-entry guard of observer; selection still uses only prior volumes.
            allowed={v['day']:v['entry_expiry_allowed'] for v in selection if v['asset']==asset and v['scenario']==scenario}
            t=t[t.date.map(allowed).fillna(False)]
            t['asset']=asset;t['scenario']=scenario;t['strict_exit']=strict;t['source']='reconstructed_minute_bars'
            alltrades.append(t)
            a=a[(a.date>='2026-11-11')&(a.date<='2026-11-17')].copy();a['asset']=asset;a['scenario']=scenario;a['strict_exit']=strict;allaudit.append(a)
trades=pd.concat(alltrades,ignore_index=True)
trades.to_csv(OUT/'trades.csv',index=False,encoding='utf-8-sig')
pd.concat(allaudit,ignore_index=True).to_csv(OUT/'audit.csv',index=False)
pd.DataFrame(selection).to_csv(OUT/'contract_selection.csv',index=False)
summary=[]
for r in RULES:
    blocked=[]
    if r.book:blocked.append('нет исторических снимков стакана')
    if r.quotes:blocked.append('нет исторической bid/ask mid-истории')
    if r.news:blocked.append('свечной движок не воспроизводит PIT-новостной фильтр; требуется отдельный адаптер и проверка календаря')
    for scenario in ['policy_roll','frozen_contract']:
        for strict in [False,True]:
            t=trades[(trades.key==r.key)&(trades.scenario==scenario)&(trades.strict_exit==strict)]
            c=t[t.status.eq('closed')]
            summary.append(dict(key=r.key,name=r.name,asset=r.asset,scenario=scenario,strict_exit=strict,recoverable=not blocked,limitation='; '.join(blocked),closed=len(c),unresolved=int(t.status.ne('closed').sum()),stale_proxy_exits=int(t.exit_price_source.eq('stale_last_proxy').sum()),sum_pct=c.net.sum() if len(c) else None,mean_pct=c.net.mean() if len(c) else None,worst_pct=c.net.min() if len(c) else None,best_pct=c.net.max() if len(c) else None))
s=pd.DataFrame(summary);s.to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
# Reconstruct only the missed exit of the two actually observed paper entries.
old=pd.read_csv(ROOT/'reports/status_2026-11-18/closed_trades.csv')
corrections=[]
for _,r in old[old.interrupted].iterrows():
    cutoff=pd.Timestamp(r.deadline)
    b=bars[(bars.secid=='CCX6')&(bars.begin>=cutoff)&(bars.begin<=cutoff+pd.Timedelta(minutes=10))&(bars.volume>0)].sort_values('begin')
    if b.empty:corrections.append(dict(key=r.key,status='unresolved_no_exit_bar'));continue
    x=b.iloc[0];xp=x.open-r.side*.05
    net=r.side*(xp/r.entry-1)*100-OBSERVED_SIDE_PCT*100*(1+xp/r.entry)
    corrections.append(dict(key=r.key,status='reconstructed_exit_proxy',observed_entry_at=r.entry_at,observed_entry=r.entry,planned_deadline=r.deadline,proxy_bar=str(x.begin),proxy_exit=xp,reconstructed_net_pct=net,outage_record_net_pct=r.net_pct))
cor=pd.DataFrame(corrections);cor.to_csv(OUT/'interrupted_exit_reconstruction.csv',index=False,encoding='utf-8-sig')
def table(df):
    def f(v):return '—' if pd.isna(v) else f'{v:.3f}' if isinstance(v,float) else str(v)
    return '\n'.join(['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |']+['| '+' | '.join(f(v) for v in row)+' |' for row in df.itertuples(index=False,name=None)])
main=s[(s.scenario=='policy_roll')&~s.strict_exit&s.recoverable]
columns={'name':'Стратегия','asset':'Актив','closed':'Закрытых','unresolved':'Не закрыто','stale_proxy_exits':'Устаревший выход','sum_pct':'Сумма, %','mean_pct':'Средняя, %'}
text='''# Восстановление пропущенных дней, 18 ноября 2026

Восстановлены исторические свечи и отдельный расчёт 16 из 25 правил за **11–17 ноября**. 18 ноября ещё не завершено и в полный дневной бэктест не включено. 11 ноября пересчитан целиком для корректного формирования сигналов и закрытия позиций: он частично пересекается с наблюдениями, поэтому результаты нельзя просто прибавлять к форвард-журналу.

Это **реконструкция по минутным OHLCV**, а не восстановленный наблюдённый фронт-тест. Исходные events/state и старые журналы не изменены. Исторический bid/ask, очередь и точное исполнение недоступны. Комиссия модельная; проценты от номинала, не депозита. Полный список ограничений по 9 остальным правилам находится ниже.

## Данные и метод

- Finam API, 6 контрактов × 10 дней (8–17 ноября): 60 успешных ответов. Дни 8–10 ноября нужны для выбора контракта по предыдущим объёмам.
- История прогрева скопирована с сервера до 11 ноября. Она содержит ранее использованную склейку; её ограничения сохраняются.
- Основной сценарий `policy_roll`: 11 ноября тот же контракт, что был у наблюдателя; далее ежедневный выбор по объёму предыдущих трёх календарных дней, с исключением контрактов за два дня до экспирации. Контрфактический сценарий предполагает работающий наблюдатель и штатные внутридневные выходы.
- `frozen_contract` — чувствительность при сохранении старых контрактов, также с запретом новых входов перед экспирацией. Не выдаётся за фактическую историю роллирования.
- Даты экспирации взяты из сохранённой выгрузки спецификаций 18 ноября; это явно позднее полученные метаданные. Будущие цены и объёмы при выборе не используются.
- Сигналы, издержки и свечная модель исполнения — существующий замороженный движок, без подбора параметров.
- Дополнительно каждый сценарий пересчитан со строгим выходом: при отсутствии допустимой свежей свечи сделка остаётся unresolved, а не получает фиктивный выход. Неполные результаты со strict_exit нельзя сравнивать только по сумме прибыли.
- Выходные с пустым ответом API отражены как отсутствие свечей, а не синтетические нулевые цены. Полное биржевое покрытие одним успешным ответом API не доказано; coverage.csv сохраняет число свечей по каждому запросу.

## Основной сценарий (включая явно отмеченные устаревшие свечные выходы)

'''+table(main[list(columns)].rename(columns=columns))
text+='\n\n## Две позиции, зависшие на время отключения\n\nВходы оставлены фактически записанными в бумажном журнале. Выход смоделирован по первой торговой минутной свече не ранее планового времени, в пределах 10 минут, с половиной тика проскальзывания. Это отдельная оценка; исходные +5.4% за неделю не переписаны.\n\n'+table(cor)
text+='\n\n## Что нельзя полноценно восстановить этим способом\n\n'+table(s[(s.scenario=='policy_roll')&~s.strict_exit&~s.recoverable][['name','limitation']])
text+='''

## Файлы

- `summary.csv`: все 25 правил, оба сценария и строгие/обычные выходы.
- `trades.csv`: все реконструированные сделки, статус и источник цены выхода.
- `interrupted_exit_reconstruction.csv`: отдельная оценка двух пропущенных выходов какао.
- `contract_selection.csv`: контракт, предыдущий объём, экспирация и наличие свечей на каждый день.
- `coverage.csv`, `excluded_bars.csv`, `audit.csv`: покрытие и ограничения.
- `raw/`: исходные ответы API и прогрев; `manifest.csv`: контрольные суммы.

Старые дополнительные семейства «Засада», «Закат», «Полдень» не входят в этот реестр 25 правил: их рабочие журналы этой реконструкцией не изменяются. Для них нельзя переносить результаты другого движка под тем же названием.
'''
(OUT/'report_ru.md').write_text(text,encoding='utf8')
(OUT/'table.html').write_text('<!doctype html><meta charset="utf-8"><title>Восстановление 11–17 ноября</title><style>body{font:16px system-ui;margin:32px}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}p{max-width:1000px}</style><h1>Реконструкция 11–17 ноября</h1><p>Исторические свечи, не наблюдённые сделки. Не прибавлять к форварду: 11 ноября пересчитан целиком. Основной сценарий с модельным роллированием. Подробнее: report_ru.md.</p>'+main[list(columns)].rename(columns=columns).to_html(index=False,float_format=lambda v:f'{v:.3f}')+'<h2>Пропущенные выходы</h2>'+cor.to_html(index=False),encoding='utf8')
sources=list(RAW.glob('*'))+[META,Path(__file__),ROOT/'src/research_variants.py',ROOT/'src/session_clock.py',ROOT/'src/specs.py']
pd.DataFrame([dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources if p.is_file()]).to_csv(OUT/'manifest.csv',index=False)
assert len(main)==16
assert json.loads((RAW/'fetch_status.json').read_text())['errors']==[]
print(main[['key','closed','unresolved','stale_proxy_exits','sum_pct']].to_string(index=False))
print(cor.to_string(index=False))
print('Registry',registry_hash())
