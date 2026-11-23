from pathlib import Path
import pandas as pd
import hashlib

O=Path(__file__).resolve().parent/'strategy_ideas_review_2026-11-05'
O.mkdir(exist_ok=True)
data='''id\tauthors\tyear\ttitle\turl\tuse\tlimitation
S01\tFrench; Roll\t1986\tStock Return Variances: The Arrival of Information and the Reaction of Traders\thttps://www.anderson.ucla.edu/documents/areas/fac/finance/1986-3.pdf\tТорговая активность и шум важны для интерпретации движения.\tАкции США; различие дисперсии не доказывает прибыльный утренний fade на MOEX.
S02\tRoll\t1984\tA Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient Market\thttps://doi.org/10.1111/j.1540-6261.1984.tb03897.x\tСпред способен создавать отрицательную зависимость наблюдаемых изменений цены.\tВозврат last-price не равен исполнимому возврату bid/ask.
S03\tLo; MacKinlay\t1990\tAn Econometric Analysis of Nonsynchronous Trading\thttps://web.mit.edu/~alo/www/Papers/lo-mackinlay-90a.html\tРедкие несинхронные сделки влияют на автокорреляции.\tНужны согласованные времена доступности; это не готовый alpha-фильтр.
S04\tCampbell; Grossman; Wang\t1993\tTrading Volume and Serial Correlation in Stock Returns\thttps://web.mit.edu/wangj/www/pap/CampbellGrossmanWang93.pdf\tМодель компенсации за предоставление ликвидности при временном давлении.\tОбъём не универсальный признак новостей или шума; исследовались акции.
S05\tNagel\t2012; working paper 2011\tEvaporating Liquidity\thttps://www.nber.org/system/files/working_papers/w17653/w17653.pdf\tДоходность коротких разворотов как предоставления ликвидности меняется с состоянием рынка.\tАкции и VIX не переносятся непосредственно на отдельный товар.
S06\tCont; Kukanov; Stoikov\t2014; preprint 2010\tThe Price Impact of Order Book Events\thttps://arxiv.org/abs/1011.6402\tДисбаланс потока и глубина связаны с краткосрочной ценой.\tМинутные OHLC не заменяют события книги для оценки OFI.
S07\tHuang; Lehalle; Rosenbaum\t2015; preprint 2013\tSimulating and Analyzing Order Book Data: The Queue-Reactive Model\thttps://arxiv.org/abs/1312.0563\tСостояние очередей полезно для симуляции исполнения.\tБез событий книги нельзя честно откалибровать точную модель очереди.
S08\tAvellaneda; Stoikov\t2008\tHigh-Frequency Trading in a Limit Order Book\thttps://math.nyu.edu/inmemoriam/avellaneda/HighFrequencyTrading.pdf\tРиск запаса позиции и интенсивности исполнений влияют на котирование.\tТеоретические интенсивности не являются готовыми настройками для редкого сока.
S09\tHolmberg; Lönnbark; Lundström\t2013; working paper 2012\tAssessing the Profitability of Intraday Opening Range Breakout Strategies\thttps://www.econ.umu.se/ueslpnr/ues845.pdf\tМетодология проверки ORB, включая нефтяные фьючерсы.\tМодельные предпосылки и иной рынок не подтверждают наш ORB30.
S10\tLundström\t2019\tDay Trading Returns Across Volatility States\thttps://www.diva-portal.org/smash/get/diva2%3A1521889/FULLTEXT01.pdf\tРезультаты ORB в исследованных фьючерсах зависят от состояния волатильности.\tРежим должен быть определим до входа, а не по результату дня.
S11\tZarattini; Barbon; Aziz\t2024; revision 2025\tA Profitable Day Trading Strategy for the U.S. Equity Market\thttps://concretumgroup.com/wp-content/uploads/2026/02/A-Profitable-Day-Trading-Strategy-For-The-U.S.-Equity-Market.pdf\tВ рабочей статье существенен отбор акций с необычным участием.\tШирокий stock-selection не равен торговле единственным контрактом сока; SFI working paper.
S12\tGao; Han; Li; Zhou\t2018\tMarket Intraday Momentum\thttps://profiles.wustl.edu/en/publications/market-intraday-momentum/\tВ ETF найдена связь ранних и поздних доходностей, зависящая от условий дня.\tНе точный аналог ORB; также контрпример универсальности возврата.
S13\tRoll\t1984\tOrange Juice and Weather\thttps://authors.library.caltech.edu/records/2de2j-w4z25\tИсторическое исследование связи фьючерсов сока и погодной информации.\tГеография производства и выборка исторические; их доли не относятся автоматически к 2026.
S14\tBoudoukh; Richardson; Shen; Whitelaw\t2007\tDo Asset Prices Reflect Fundamentals? Freshly Squeezed Evidence from the OJ Market\thttps://people.stern.nyu.edu/rwhitela/papers/fcoj%20jfe07.pdf\tНелинейная связь с фундаментальными условиями объясняет движение в отдельных состояниях.\tДвижение без известной нам новости нельзя автоматически назвать шумом.
S15\tMoreira; Muir\t2017\tVolatility-Managed Portfolios\thttps://onlinelibrary.wiley.com/doi/full/10.1111/jofi.12513\tИзменение экспозиции по оценённому риску заслуживает отдельного опыта.\tРезультат других портфелей не гарантирует улучшения нашего внутридневного сигнала.
S16\tKaminski; Lo\t2014\tWhen Do Stop-Loss Rules Stop Losses?\thttps://dspace.mit.edu/entities/publication/bb69ca4b-0cdc-487f-831d-63b2e84fafee\tЭффект stop-loss зависит от процесса доходностей.\tСтоп не гарантирует повышение доходности и исполнение по порогу; иные стратегии в работе.
S17\tLeung; Li\t2015; preprint 2014\tOptimal Mean Reversion Trading with Transaction Costs and Stop-Loss Exit\thttps://arxiv.org/abs/1411.5062\tИздержки и ограничение убытка совместно влияют на вход и выход.\tПредполагается mean-reverting OU-spread; его наличие у нас ещё не установлено.
S18\tWhite\t2000\tA Reality Check for Data Snooping\thttps://onlinelibrary.wiley.com/doi/10.1111/1468-0262.00152\tВывод о победителе должен учитывать испытанные альтернативы.\tПолная временная матрица старого поиска неизвестна; полный тест не заявляется.
S19\tSullivan; Timmermann; White\t1999\tData-Snooping, Technical Trading Rule Performance, and the Bootstrap\thttps://papers.ssrn.com/sol3/papers.cfm?abstract_id=160330\tБутстрап торговых правил нужно связывать с набором просмотренных правил.\tПовторение только победителей не устраняет selection bias.
S20\tHansen\t2005\tA Test for Superior Predictive Ability\thttps://papers.ssrn.com/sol3/papers.cfm?abstract_id=264569\tПроверка превосходства учитывает множество сравнений.\tНужны полные ряды конкурировавших моделей и согласованный benchmark.
S21\tBailey; López de Prado\t2014\tThe Deflated Sharpe Ratio\thttps://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf\tSharpe победителя завышается отбором и ненормальностью доходностей.\tНе следует выдавать убедительный DSR при неизвестном полном числе испытаний.
S22\tBailey; Borwein; López de Prado; Zhu\tworking paper 2015; journal 2017\tThe Probability of Backtest Overfitting\thttps://www.davidhbailey.com/dhbpapers/backtest-prob.pdf\tCSCV/PBO оценивают устойчивость выбора конфигурации.\tНужна матрица испытаний; случайная cross-validation не заменяет временной проверки.
S23\tHarvey; Liu; Zhu\t2016\t… and the Cross-Section of Expected Returns\thttps://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.PDF\tМассовый поиск эффектов требует более строгих статистических выводов.\tФакторный порог значимости нельзя буквально перенести на наши правила.
S24\tPolitis; Romano\t1994\tThe Stationary Bootstrap\thttps://doi.org/10.1080/01621459.1994.10476870\tСлучайные блоки сохраняют часть локальной временной зависимости.\tСтационарность и смена режимов ограничивают интерпретацию.
S25\tLedoit; Wolf\t2004\tHoney, I Shrunk the Sample Covariance Matrix\thttps://ledoit.net/honey.pdf\tРегуляризация снижает шум ковариационной оценки.\tОптимизатор не создаёт отсутствующие сопоставимые денежные данные.
S26\tAng; Timmermann\t2012; working paper 2011\tRegime Changes and Financial Markets\thttps://www.nber.org/papers/w17182\tСредние, риски и зависимости меняются между состояниями рынка.\tНаши заданные стрессы не равны оценённой авторами модели.
'''
from io import StringIO
p=pd.read_csv(StringIO(data),sep='\t')
p['access_note']='Проверены первичная аннотация/доступные фрагменты или PDF; чтение полного текста всех работ не заявляется.'
p.loc[p.id=='S18','access_note']='Проверены первичная страница издателя и библиография; полный доступ ограничен.'
assert len(p)==26
p.to_csv(O/'papers.csv',index=False,encoding='utf-8-sig')
docs=[
('D01','ICE Coffee C Futures','https://www.ice.com/products/15/Coffee-C-Futures','Открытие04:15NY, закрытие13:30'),
('D02','ICE regular trading hours, September2026','https://status.ice.com/publicdocs/futures_us/ICE_Futures_US_Regular_Trading_Hours.pdf','Часы трёх товаров и особенности последних дней'),
('D03','ICE FCOJ-A Futures','https://www.ice.com/products/30','Сок08:00–14:00NY, собственная спецификация'),
('D04','ICE temporary hours, March2026','https://www.ice.com/publicdocs/futures_us/exchange_notices/ICE_Futures_US_DST_Start20260211.pdf','Переходные недели требуют уведомлений'),
('D05','MOEX CCX6','https://www.moex.com/ru/derivatives/futures-on-commodity/ccx6','КотировкаRUB/кг'),
('D06','MOEX KCX6','https://www.moex.com/ru/derivatives/futures-on-commodity/kcx6','КотировкаUSD/фунт'),
('D07','MOEX OJF7','https://www.moex.com/ru/derivatives/futures-on-commodity/ojf7','КотировкаUSD/фунт; собственный размер контракта')]
pd.DataFrame(docs,columns=['id','title','url','use']).to_csv(O/'official_sources.csv',index=False,encoding='utf-8-sig')
reading='# Аннотированная библиотека\n\n26 исследований и7 официальных источников. Это тематическая подборка, не исчерпывающий систематический обзор. Некоторые работы доступны по аннотации/фрагментам, полное прочтение всех PDF не заявляется.\n\n'
for r in p.itertuples(index=False):
    reading+=f'**{r.id}. {r.authors} ({r.year}) — [{r.title}]({r.url}).** {r.use} Ограничение: {r.limitation}\n\n'
for i,title,url,use in docs:
    reading+=f'**{i}. [{title}]({url})** — {use}.\n\n'
(O/'reading_list.md').write_text(reading,encoding='utf8')
plan=[
('C0','P0','Все, особенно кофе','Календарь','Официальное расписание против текущего, без автоматического сдвига входов','Notices ICE, даты экспирации','Полное покрытие и явные исключения'),
('Q0','P0','Все','Исполнимые цены','Last-price baseline против fresh-mid сигнала и исполнения bid/ask','BBO/лента/стакан с known_at','Net после всех издержек, возраст цен, задержка'),
('R0','P0','Все вместе','Денежный риск','Постоянный размер против простого лимита риска без смены alpha','История контрактов, стоимости тика, ГО','Рублёвый DD/ES, резерв и общий риск актива'),
('H1','P1','Гибрид кофе','Перекрытие компонентов','Текущий гибрид против отдельно overnight и morning, три версии','Свежие сопоставимые цены трёх опор','Стабильный net, вклад компонентов и turnover'),
('E1','P1','Вечерний кофе','Вчерашний якорь','Последняя цена против одного заранее выбранного короткого VWAP','Сделки и BBO возле прошлого закрытия','Net вне обучения; отдельные roll/праздник/обычные дни'),
('C1','P1','Раннее какао','Фаза рынка','10:30 против двух заранее заданных ICE-relative входов','Официальный календарь и свежие котировки','Сезонная устойчивость net и левого хвоста'),
('C2','P1','Обычное какао','Длительность удержания','Профиль по фазам; затем один зафиксированный ранний выход','MOEX/ICE/FX с правильными сроками','Сохранение net при уменьшении tail-risk'),
('T1','P1','Тишина сок','Неблагоприятный отбор','Baseline1.5% против одного фильтра состояния книги','BBO/лента/глубина; точная очередь при возможности','Markout1/5/15мин, границы fill и net'),
('T2','P2','Тишина сок','Time-stop','Один заранее заданный срок против текущего; отступ неизменен','Путь после fill по доступной стороне','ES/DD вместе со средним, без ухудшения реального fill'),
('O1','P1','ORB сок','Участие в пробое','ORB30 против одного RVOL/ликвидностного фильтра','Объём сопоставимого времени, BBO/depth','Net и частота; никакого итогового дневного объёма до входа'),
('O2','P1','ORB сок','Ограничение хвоста','Без стопа против противоположной границы и одного time-stop','Лента/порядок intrabar/ликвидность при стопе','Gap-aware net, ES/DD, пропуски; не обещать точную цену стопа'),
('N0','P1','Соковые версии','Новая информация','Сначала разметка событий, затем один фильтр','Публикации с временем доступности','События/обычные дни; никакой разметки по будущему PnL'),
('V0','P0','Все опыты','Защита от перебора','Одна замена за опыт, фиксирование правил до новых наблюдений','Реестр попыток и дневные ряды всех версий','Net/ES/DD/cost-break-even и поправки на известный поиск')]
pd.DataFrame(plan,columns=['id','priority','strategy','hypothesis','comparison','data_needed','metrics']).to_csv(O/'experiment_plan.csv',index=False,encoding='utf-8-sig')
print('Library: 26 studies, 7 official sources, 13 proposed checks')
