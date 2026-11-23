"""Write a full registry distinguishing production variants, research and controls."""
from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/all_strategies_2026-11-04'
entries=[]
def add(id,name,role,assets,files,state,evidence):
    entries.append(dict(id=id,name=name,role=role,assets=assets,files=files,state=state,evidence=evidence))

add('D01','Рассвет основной: утренний дрейф → противоположная позиция','работающий вариант','COCOA,COFFEE','src/strategy.py;scripts/dawn_live.py;scripts/backtest_all.py','журналы + история','2 инструмента; серверный итог +311/+54 ₽ на контракт')
add('D02','Рассвет с вечера','работающий вариант','COCOA,COFFEE','src/dawn_variants.py;scripts/dawn_overnight.py','журналы + история','какао −307 ₽, кофе +131 ₽ в завершённом серверном периоде')
add('D03','Рассвет рано 10:30','работающий вариант','COCOA','src/dawn_variants.py;scripts/scan_cutoff.py;scripts/research_dawn.py','журналы + история','+703 ₽; 18 закрытых сигналов')
add('D04','Рассвет до ICE','работающий вариант','COCOA','src/dawn_variants.py;scripts/research_dawn.py','журналы + история','+354 ₽; 19 сигналов')
add('D05','Рассвет рано до ICE','работающий вариант','COCOA','src/dawn_variants.py;scripts/research_dawn.py','журналы + история','+680 ₽; 18 сигналов')
add('D06','Рассвет до схождения и варианты выхода A–F','вариант + исследование выходов','COCOA','scripts/research_dawn_converge.py;src/basis.py','один вариант в журнале; остальные в исследовании','полное/половинное схождение; запасной выход ICE/конец сессии; первый бар ICE')
add('D07','Рассвет гибрид: среднее утреннего и вечернего z','работающий вариант','COFFEE','scripts/research_dawn.py;src/dawn_variants.py','журналы + история','+104 ₽; 12 сигналов; результат чувствителен к лучшему дню')
add('D08','Вход 11:45: новый дрейф либо старый сигнал с задержкой','исследовательский вариант','COCOA,COFFEE','scripts/research_dawn.py;scripts/scan_cutoff.py','отдельного журнала нет','оба варианта явно реализованы в исследовании')
add('D09','Выход Рассвета в 14:00 и другие времена','исследовательский вариант','COCOA,COFFEE','scripts/research_dawn.py;scripts/robustness.py','отдельного журнала нет','сравнение с закрытием ICE и сессии')
add('D10','Размер/отбор по силе |z|','модификатор','COCOA,COFFEE','scripts/research_dawn.py;scripts/sizing.py','исследование','группы |z| 0.75–1,1–1.5,1.5–2,>2; sizing отдельно от нового сигнала')
add('D11','Ночной дрейф, вечерний дрейф, их сочетание с утром','исследование сигналов','COCOA,COFFEE','scripts/dawn_overnight.py','часть перенесена в С ВЕЧЕРА/ГИБРИД','остальные комбинации не отдельные работающие боты')
add('D12','Порог z, lookback, время отсечки и состав сигнала','сетка параметров','COCOA,COFFEE','scripts/robustness.py;scripts/validate_asset.py;scripts/scan_cutoff.py','исследования устойчивости','варианты параметров не независимые стратегии')

for id,name,file in [('A01','Засада','ambush'),('A02','Засада на рассвете','ambush_dawn'),
                      ('A03','Засада по шкале','ambush_scale'),('A04','Засада по шкале 11:45','ambush_scale_late'),
                      ('A05','Засада с фильтром','ambush_filter')]:
    add(id,name,'работающий теневой вариант','COCOA','scripts/ambush_live.py;scripts/ambush_backfill.py;scripts/backtest_all.py',
        'отдельный журнал '+file+'_journal.csv','в последовательном серверном пересчёте отрицателен')
add('A06','Пассивный лимитный вход в Рассвет вместо рынка','исполнительный вариант','COCOA','scripts/ambush_entry.py','исследование','не равен самостоятельной Засаде; цена входа против пропущенных сделок')
add('A07','Односторонний пассивный скальпинг, особенно продажи','самостоятельная ранняя гипотеза','COCOA,COFFEE','scripts/ambush_scalp.py;scripts/ambush_postmortem.py','старые положительные результаты переоценивались','поздний backtest_all описывает ошибку выбора из будущих исполнений')
add('A08','Стопы, тейки, время удержания 30/60/90/120 минут','модификатор Засады','COCOA','scripts/ambush_stops.py;scripts/research_ambush.py','отдельных журналов вариантов нет','есть консервативное правило стоп первым при неоднозначном баре')
add('A09','Сторона по z: фиксированное смещение и плавная шкала','исследование выбора стороны','COCOA','scripts/ambush_z_bias.py;scripts/research_ambush_scale1145.py','часть перенесена в A02–A04','отдельный эффект и калибровка шкалы проверялись')
add('A10','Fade против break; окно/отступ/цель/стоп/удержание','массовая сетка','COCOA,COFFEE','scripts/research_ambush_improve.py;data/backtest_all/improve_scan_COCOA.csv;data/backtest_all/improve_scan_COFFEE.csv','2700 сохранённых строк конфигураций','не все строки финалисты; TRAIN-перебор нельзя ранжировать как форвард')
add('A11','Режим по движению часа, волатильности, объёму и времени','фильтры Засады','COCOA,COFFEE','scripts/research_ambush.py;data/backtest_all/stage4.py','исследования','часть — предшественник текущего варианта С ФИЛЬТРОМ')

add('Q01','Тишина утром до открытия ICE','работающее семейство','COCOA,COFFEE,ORANGE','scripts/dusk_live.py;scripts/research_improve2.py','3 комбинации в одном morning-журнале','выход к открытию ICE; последовательный и перекрывающийся учёт различаются')
add('Q02','Закат после закрытия ICE','работающее семейство','COCOA,COFFEE','scripts/dusk_live.py;scripts/research_ambush_improve.py;data/backtest_all/evening_trades.csv','исторические сделки + журнал','100 исторических последовательных сделок в отдельном CSV; серверный журнал пока без исполнения')
add('Q03','Тихий день целиком: ICE закрыта, MOEX торгует','режим Тишины','COCOA,COFFEE,ORANGE','scripts/research_other.py;scripts/dusk_live.py','не отдельный процесс и не отдельный журнал','в коде общий режим; исторические численные выводы отдельно описаны для какао/кофе')
add('Q04','Тишина на соке: утренние входы, более долгое удержание','отдельная исследовательская постановка','ORANGE','scripts/research_other.py;scripts/research_ambush_improve.py','воспроизведена на старом кэше','+0.237/+0.297% на цикл до/после 01.01.2026; это не выход строго перед открытием ICE')
add('Q05','Опора на цену закрытия ICE вместо последней цены','вариант Заката','COCOA,COFFEE','data/backtest_all/stage3.py;scripts/research_ambush_improve.py','не взят в рабочее правило','исследуется вместе с половинной/полной целью')
add('Q06','Валютный фильтр Заката','модификатор','COCOA','scripts/research_improve2.py','отвергнут на TRAIN по сохранённому выводу','отсеял мало наливов и ухудшил результат')
add('Q07','Плавающий отступ по волатильности','модификатор Тишины','COCOA,COFFEE,ORANGE','scripts/research_other.py;scripts/research_ambush_improve.py','не подтверждён по сохранённому выводу','не отдельный серверный контур')
add('Q08','Покупки после падений против продаж после роста','асимметрия сторон','COCOA,COFFEE,SUGAR,ORANGE','scripts/asymmetry_family.py;scripts/research_other.py','устойчивый знак не подтверждён','не считать отдельным подтверждённым альфа-сигналом')
add('Q09','Глубина исполнения, задержка старта, очередь, шаг слотов','исполнительные варианты','COCOA,COFFEE,ORANGE','data/backtest_all/realism.py;data/backtest_all/stage2.py;scripts/dusk_live.py','исследования и чувствительность','варианты 0.8/1.0/1.5%, проход 2/3/5/10 тиков, шаг 5/15 мин')

add('N01','Полдень / Opening Range Breakout','работающая стратегия','COCOA','scripts/noon_live.py;scripts/research_new_ideas.py','журнал + историческая проверка','серверный итог −361 ₽ по 41 записи; исторический TEST слабоположительный')
add('N02','ORB с фильтром ширины диапазона','модификатор Полдня','COCOA','scripts/research_improve2.py','не подтверждён','TRAIN улучшение, TEST −0.106% против +0.120% без фильтра')
add('N03','Запаздывание за ICE / lead-lag','самостоятельная гипотеза','COCOA','scripts/lag_ice.py;scripts/research_new_ideas.py','отвергнута на изученных масштабах','механизм/корреляция не перекрыли стоимость рыночного входа и выхода')
add('N04','Запаздывание за USD/RUB / Si','самостоятельная гипотеза','COCOA','scripts/lag_usdrub.py;scripts/research_more.py','не прошла порог отбора','в сохранённом TRAIN после издержек около +0.047%, t 1.2–1.6')
add('N05','Внутридневной моментум','самостоятельная гипотеза','COCOA','scripts/research_new_ideas.py','отвергнут на TRAIN','27 сочетаний окон отрицательны после издержек по сохранённому выводу')
add('N06','Утренний гэп: возврат и продолжение','самостоятельная гипотеза','COCOA,COFFEE','scripts/research_more.py','не подтвердился в TEST','при пороге 0.6% какао TRAIN +0.465%, TEST +0.044% на 15 сделках')
add('N07','Вечерний дрейф / разворот конца дня','самостоятельная гипотеза','COCOA','scripts/evening_window.py;scripts/research_more.py','слабый эффект или поглощён издержками','вход 23:14 против хода вечера; не равен пассивному Закату')
add('N08','Пара какао–кофе / относительное расхождение','парная гипотеза','COCOA,COFFEE','scripts/research_more.py','отвергнута на TRAIN','до издержек около нуля в 27 сочетаниях')
add('N09','Базис как самостоятельный внутридневной вход','гипотеза рынка/лимита','COCOA','scripts/research_new_ideas.py;data/backtest_all/stage7.py','отвергнута на TRAIN','рыночный и пассивный варианты; не тождественен выходу Рассвета по схождению')
add('N10','Рассвет на дрейфе, очищенном от курса','модификатор сигнала','COCOA,COFFEE','scripts/research_improve2.py','хуже исходного на TRAIN','сохранённые +0.302 против +0.490%, кофе +0.309 против +0.916%')
add('N11','Отмена дневной лимитки по движению ICE','исполнительный фильтр','COCOA','data/backtest_all/stage6.py;scripts/research_ambush_improve.py','не прошёл отложенную проверку','валовая TEST +0.082%, после модели издержек −0.010%')

add('M01','Двусторонний маркет-мейкинг / сбор спреда','самостоятельная гипотеза','COCOA','scripts/market_making.py','экономика отрицательна по сохранённому анализу','даже оценка с идеальным оракулом не покрывала комиссию')
add('M02','Перереакция после крупных коротких движений','самостоятельная гипотеза','COCOA','scripts/overreaction.py','не подтверждена в изученном варианте','отделялся реальный возврат от bid/ask и тонких принтов')
add('M03','Потоки вокруг клирингов','самостоятельная гипотеза','COCOA','scripts/clearing.py','значимого эффекта не найдено по сохранённым выводам','не отдельный работающий бот')
add('M04','Хоукс: прогноз интенсивности и направления','модель/гипотеза','COCOA','scripts/hawkes_intensity.py','интенсивность есть, направления нет','кластеризация не равна торгуемому преимуществу')
add('M05','Фильтр Рассвета по интенсивности','модификатор','COCOA','scripts/intensity_filter.py','не лучше случайного фильтра по сохранённому выводу','не отдельная стратегия с собственным журналом')
add('M06','16 признаков × горизонты 60/240 минут','широкий поиск','COCOA','scripts/alpha_sweep.py','ничего выше порога множественных проверок по Git/README','моментум, объём, RV, позиция в диапазоне, ускорение, серии баров, ICE momentum')
add('M07','Марковская модель направления для скальпинга','обсуждённая идея','COCOA','README.md','отдельной реализации не найдено','упоминается в разделе Хоукс/Марков; не выдавать за протестированного бота')

add('B01','Дневной/многодневный базис MOEX–ICE×FX','ранний сигнал','COCOA','scripts/analyze_basis.py;scripts/validate_basis.py','перепроверялся на перекрытие, даты и обычный откат','часть исследовательской истории, не отдельный текущий журнал')
add('B02','Внутридневной базис + утренний дрейф','раннее торговое правило','COCOA','scripts/analyze_intraday_basis.py;scripts/backtest.py','базис исключён после исправления будущего курса','Git 6238b13; начало пути к Рассвету')
add('B03','Базис кофе в дополнение к утреннему сигналу','исследование сигнала','COFFEE','scripts/coffee_basis.py','не добавил подтверждения по сохранённым выводам','не отдельный текущий бот')
add('B04','Случайный вход со стопом/тейком','контрольная стратегия','COCOA','scripts/simulate_random.py','контроль эффекта волатильности и издержек','не кандидат на реальную торговлю')
add('P01','Портфель какао+кофе и размер по ГО/просадке','портфель, не новая альфа','COCOA,COFFEE','scripts/portfolio_check.py;scripts/sizing.py;scripts/softs_correlation.py','размер и корреляция, не отдельный источник сигнала','не путать число инструментов с независимыми подтверждениями')
add('X01','Перенос утреннего отката на четыре товара ICE и девять контролей','кросс-инструментальная проверка','COCOA,COFFEE,SUGR,ORANGE; GOLD,SILV,BR,NG,Si,CNY,MIX,SBRF,NASD','scripts/cross_instrument.py;scripts/validate_asset.py;scripts/softs_correlation.py;scripts/stability_over_time.py','история и контрольная группа, не 13 отдельных работающих ботов','проверка механизма и затухания; другой способ считать число стратегий')
add('X02','Перенос пассивной Тишины на сахар, золото, Сбербанк, индекс','кросс-инструментальная проверка','SUGAR,GOLD,SBRF,MIX','scripts/research_other.py;data/backtest_all/other_assets.csv','исторические исследования без самостоятельных серверных журналов','other_assets.csv сейчас содержит только 6 строк MIX; остальные выводы сохранены в тексте исследования')

registry=pd.DataFrame(entries)
extra_sources={'Q02':['data/backtest_all/holdout.py','data/backtest_all/evening_final.py'],
               'A11':['data/backtest_all/stage5.py']}
for id,files in extra_sources.items():
    for entry in entries:
        if entry['id']==id:
            entry['files']+=';'+';'.join(files)
registry=pd.DataFrame(entries)
registry.to_csv(OUT/'strategy_registry.csv',index=False)
grid=pd.concat([pd.read_csv(ROOT/'data/backtest_all'/f'improve_scan_{a}.csv') for a in ['COCOA','COFFEE']],ignore_index=True)
grid.to_csv(OUT/'saved_parameter_grid.csv',index=False)
mods=json.loads((OUT/'modules.json').read_text(encoding='utf8'))
coverage=[]
for module in mods:
    path=module['path'].replace('\\','/')
    matched=[e['id'] for e in entries if path in e['files'].split(';')]
    coverage.append({'path':path,'strategy_ids':','.join(matched),
                     'role':'strategy/research/control' if matched else 'infrastructure/data/validation/reporting',
                     'description':module['doc'].splitlines()[0] if module['doc'] else 'Ad-hoc experiment; see source_catalog.md'})
pd.DataFrame(coverage).to_csv(OUT/'module_coverage.csv',index=False)
def md(frame):
    lines=['| ID | Ветка | Тип | Инструменты | Статус | Файлы |','|---|---|---|---|---|---|']
    for r in frame.itertuples():
        lines.append(f'| {r.id} | {r.name} | {r.role} | {r.assets} | {r.state}: {r.evidence} | '+r.files.replace(';','; ')+' |')
    return '\n'.join(lines)
(OUT/'strategy_registry.md').write_text('# Полный реестр стратегий, модификаторов и контрольных гипотез\n\n'
    'Строки реестра не являются независимыми доходностями. У исследовательских вариантов без отдельного журнала нет самостоятельного серверного PnL.\n\n'+md(registry),encoding='utf8')
print('Registry entries',len(registry),'canonical modules mapped',len(coverage),'saved parameter rows',len(grid))
