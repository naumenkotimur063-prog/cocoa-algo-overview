"""Торговое правило: гасим утреннее движение. Работает на любом товаре ICE.

Сигнал использует утренний дрейф до фиксированной отсечки. Эта отсечка
не равна фактическому времени открытия ICE; часы рынка задаются отдельно.

В 11:00 считаем дрейф от первой сделки дня, сравниваем с нормой за прошлые
60 дней и, если отклонение больше порога, входим ПРОТИВ него. Закрываемся
на закрытии сессии.

Проверено на какао и кофе; контрольная группа из девяти инструментов без
слепого окна эффекта не показывает (см. README).

Весь сигнал считается по ценам Мосбиржи через открытый ISS: ни токена, ни
платных данных не требуется. Брокер нужен только для исполнения сделки.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from . import iss
from .specs import SPECS
from .continuous import causal_front_bars
from .storage import atomic_json, atomic_parquet

ROOT_DATA = Path(__file__).resolve().parents[1] / "data"

ICE_OPEN_HOUR = 11        # историческое имя: отсечка сигнала, а не часы ICE
RULES_VERSION = "2026-11-04-causal-contracts"
CURRENT_RULES_SINCE = "2026-11-05"
LOOKBACK = 60             # дней для нормировки сигнала
# Порог входа в стандартных отклонениях. До 15.09.2026 был 1.0 (выбран до теста).
# С 15.09.2026 - 0.75 по решению пользователя. Бэктест при цене 10:59, окно 60:
#   какао 1.0: +55.0% Sharpe 0.98   0.75: +94.6% Sharpe 1.31, обе половины в плюсе
#   кофе  1.0: +32.3% Sharpe 0.88   0.75: +55.0% Sharpe 1.33, последние 40% -1.4%
# Дни форвард-теста 08.09-15.09 пересчитаны задним числом и для этого порога
# независимой проверкой НЕ являются.
ENTRY_Z = 0.75
RULE_SINCE = "2026-09-15"   # с какого дня порог 0.75 действует вживую
MIN_HISTORY = 20          # меньше этого нормировке верить нельзя
MONTH_CODES = "FGHJKMNQUVXZ"

TRADED = ["COCOA", "COFFEE"]

# Два определения дрейфа до 11:00:
#   morning - РАССВЕТ:           закрытие бара 07:00 -> закрытие бара 10:59
#   evening - РАССВЕТ С ВЕЧЕРА:  закрытие ICE накануне -> закрытие бара 10:59
# ICE по какао и кофе закрывается в 13:30 по Нью-Йорку: летом это 20:30 МСК,
# зимой 21:30. Фиксированные 20:30 зимой захватывали бы час, когда ICE ещё
# торгует, а смысл окна именно в отсутствии внешнего ориентира.
# Бэктест 17.09.2026, порог 0.75, окно 60:
#   какао morning +78% Sharpe 1.12   evening +60% Sharpe 0.82
#   кофе  morning +61% Sharpe 1.56   evening +71% Sharpe 2.28
MODES = ("morning", "evening")
EVENING_SINCE = "2026-09-17"   # с какого дня РАССВЕТ С ВЕЧЕРА идёт вживую   # инструменты с достаточной ликвидностью


@dataclass
class Signal:
    asset: str
    date: str
    symbol: str
    price_open: float
    price_11: float
    drift_pct: float
    norm_mean: float
    norm_std: float
    z: float
    side: int                 # +1 лонг, -1 шорт, 0 вне рынка
    reason: str
    mode: str = "morning"

    def as_dict(self) -> dict:
        return asdict(self)

    def trigger_price(self, side: int) -> float:
        """Цена на 11:00, при которой сработал бы вход в указанную сторону.

        Обратный ход от порога: z = (дрейф - среднее) / откл, а дрейф - это
        (цена_11 / цена_открытия - 1). Значит пороговая цена восстанавливается
        однозначно. Показывает, насколько близко было к сделке.

        side=-1 - порог для шорта (цена выше нормы), side=+1 - для лонга.
        """
        z_needed = -side * ENTRY_Z
        drift_needed = self.norm_mean + z_needed * self.norm_std
        return self.price_open * (1 + drift_needed / 100)

    def describe(self) -> str:
        act = {1: "ЛОНГ", -1: "ШОРТ", 0: "ВНЕ РЫНКА"}[self.side]
        if self.mode == "hybrid":
            return (f"{self.date}  {self.symbol} ({SPECS[self.asset].name})\n"
                    f"  цена сигнала      : {self.price_11:10.3f}\n"
                    f"  z гибрид          : {self.z:+10.2f}   (порог {ENTRY_Z})\n"
                    f"  РЕШЕНИЕ           : {act} — {self.reason}")
        name = SPECS[self.asset].name
        return (
            f"{self.date}  {self.symbol} ({name})\n"
            f"  {('первая сделка дня ' if self.mode == 'morning' else 'закрытие ICE вчера')}: "
            f"{self.price_open:10.3f}\n"
            f"  цена на 11:00     : {self.price_11:10.3f}\n"
            f"  {('утренний дрейф    ' if self.mode == 'morning' else 'дрейф с вечера    ')}: "
            f"{self.drift_pct:+10.2f}%\n"
            f"  норма за {LOOKBACK} дней : среднее {self.norm_mean:+.2f}%, "
            f"откл {self.norm_std:.2f}%\n"
            f"  z-оценка          : {self.z:+10.2f}   (порог {ENTRY_Z})\n"
            f"  вход в ШОРТ при   : {self.trigger_price(-1):10.3f} "
            f"и выше  (z > +{ENTRY_Z})\n"
            f"  вход в ЛОНГ при   : {self.trigger_price(+1):10.3f} "
            f"и ниже  (z < -{ENTRY_Z})\n"
            f"  РЕШЕНИЕ           : {act} — {self.reason}"
        )


def ice_close_minute(d: date) -> int:
    """Минута дня по МСК, в которую закрывается ICE: 13:30 по Нью-Йорку."""
    from datetime import datetime, time
    from zoneinfo import ZoneInfo
    t = datetime.combine(d, time(13, 30), tzinfo=ZoneInfo("America/New_York"))
    t = t.astimezone(ZoneInfo("Europe/Moscow"))
    return t.hour * 60 + t.minute


def _candidate_secids(asset: str, start: date, end: date) -> list[str]:
    """Коды контрактов, которые могли торговаться в интервале.

    Брать только сейчас торгующиеся НЕЛЬЗЯ: внутри окна нормировки фронтальным
    был другой, уже истёкший контракт. Если его пропустить, норма посчитается
    по ценам неликвидного дальнего контракта и порог входа поедет.
    """
    # Перебор стоит 48 запросов к ISS на инструмент и занимает около двух минут.
    # Для боевого контура это критично: пока идёт поиск, цена уходит, и решение,
    # принятое по бару 11:00, исполнялось бы уже по цене 11:05. Список контрактов
    # за день не меняется, поэтому кэшируем его на сутки.
    cache = ROOT_DATA / "contracts_cache.json"
    key = f"{asset}:{start}:{end}"
    try:
        store = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        store = {}
    if store.get(key):
        return store[key]

    prefix = SPECS[asset].prefix
    years = {str(y % 10) for y in range(start.year, end.year + 2)}
    found = []
    for y in sorted(years):
        for m in MONTH_CODES:
            secid = f"{prefix}{m}{y}"
            if not iss.candles(secid, str(start), str(end), iss.D1).empty:
                found.append(secid)

    store = {k: v for k, v in store.items() if k.startswith(f"{asset}:") is False}
    store[key] = found
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(cache, store)
    except OSError:
        pass
    return found


def _today_from_finam(bars: pd.DataFrame, require_finam: bool = False) -> pd.DataFrame:
    """Заменить бары СЕГОДНЯШНЕГО дня на бары Финама.

    Бесплатные минутные бары ISS отстают на 15-16 минут. Найдено 17.09.2026:
    вход в 11:00:20 брал "цену на 11:00" из закрытия бара около 10:44, а
    бэктест и восстановление пропусков - из бара 10:59. 16.09 это дало
    z=-0.95 (ЛОНГ) вживую против z=-0.60 (вне рынка) по полным данным.

    Бары Финама идут без задержки и за завершённые минуты совпадают с ISS
    на 100% (проверено по 16.09, 996 баров). История для нормы остаётся из
    ISS, подменяется только текущий день. Если Финам недоступен, бары ISS
    остаются как есть, а в лог уходит предупреждение.
    """
    today = pd.Timestamp(date.today())
    if bars.empty or bars["date"].max() < today - pd.Timedelta(days=3):
        if require_finam:
            raise RuntimeError("Нет актуального контракта для свежих баров")
        return bars
    todays = bars[bars["date"] == today]
    secid = (todays["secid"].iloc[-1] if not todays.empty
             else bars["secid"].iloc[-1])
    try:
        from .marketdata import finam_candles
        f = finam_candles(secid, str(today.date()), str(today.date()), 1)
    except Exception as e:                      # noqa: BLE001
        if require_finam:
            raise RuntimeError("Свежие бары Финама не подтверждены; торговля запрещена") from e
        print(f"ВНИМАНИЕ: бары Финама недоступны ({type(e).__name__}), "
              f"сегодняшний сигнал считается по ISS с задержкой 15 минут")
        return bars
    f = f[f["begin"].dt.normalize() == today]
    if f.empty:
        if require_finam:
            raise RuntimeError("Финам не вернул сегодняшние бары")
        return bars
    f = f.copy()
    f["date"] = f["begin"].dt.normalize()
    return (pd.concat([bars[bars["date"] != today], f[bars.columns]], ignore_index=True)
            .sort_values("begin").reset_index(drop=True))


def front_contract_bars(asset: str, days: int = 150) -> pd.DataFrame:
    """Минутки фронтального контракта за последние N дней."""
    today = date.today()
    start, end = today - timedelta(days=days+5), today + timedelta(days=1)

    frames = []
    for secid in _candidate_secids(asset, start, end):
        df = iss.candles(secid, str(start), str(end), iss.M1)
        if not df.empty:
            frames.append(df)
    if not frames:
        raise RuntimeError(f"ISS не отдал свечи по контрактам {asset}")

    bars = pd.concat(frames, ignore_index=True)
    bars["date"] = bars["begin"].dt.normalize()
    out = causal_front_bars(bars)
    return _today_from_finam(out)


SESSION_START_HOUR = 7        # непрерывные торги на FORTS начинаются в 07:00


def daily_drift(bars: pd.DataFrame, mode: str = "morning",
                cut_min: int = ICE_OPEN_HOUR * 60) -> pd.DataFrame:
    """Дрейф от первой сделки НЕПРЕРЫВНЫХ торгов (07:00) до 11:00.

    Аукцион открытия в 06:59 исключён намеренно. Это другой механизм
    ценообразования, и его отпечаток бывает объёмом в один контракт: 26.08.2026
    у кофе аукцион дал 3.424 при одной сделке, а торги открылись на 3.432 -
    разница 0.23% при стандартном отклонении дрейфа 0.53%. Один случайный лот
    сдвигал z почти на единицу и переворачивал решение.

    Побочно это делает сигнал независимым от источника данных: ISS отдаёт бар
    06:59, Финам нет. С аукционом первая сделка расходилась в 20 днях из 42,
    без него - в 3. Ради этого изменение и внесено; доходность при этом почти
    не изменилась (какао даже чуть хуже: Sharpe 1.00 -> 0.95, кофе 2.12 -> 2.66).
    """
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    # СТРОГО меньше 11:00. Бар с началом в 11:00 закрывается в 11:00:59: с ним
    # "цена на 11:00" была ценой на 11:00:59. Вечерний расчёт видел эту минуту
    # целиком, а боевой вход в 11:00:02 - две секунды от неё, и 14.09.2026
    # решения разошлись: кофе z=-0.52 вживую и z=-1.13 вечером. Закрытие бара
    # 10:59 полностью известно в 11:00:00 и одинаково для всех контуров.
    # cut_min - минута сигнала: 660 (11:00) у основного РАССВЕТА,
    # 630 (10:30) у РАССВЕТА РАНО. Бар cut_min в расчёт не входит.
    before = bars[(mins >= SESSION_START_HOUR * 60) & (mins < cut_min)]

    g = before.groupby("date")
    out = pd.DataFrame({
        "secid": g["secid"].last(),
        "p_open": g["close"].first(),
        "p_11": g["close"].last(),
    }).reset_index()
    out["drift_pct"] = (out["p_11"] / out["p_open"] - 1) * 100
    out = out.sort_values("date").reset_index(drop=True)
    if mode == "morning":
        return out

    # evening: отсчёт от последней цены накануне ДО закрытия ICE.
    day = bars["date"].dt.date
    close_min = day.map({d: ice_close_minute(d) for d in day.unique()})
    ev = bars[mins < close_min].groupby("date")
    eve = pd.DataFrame({"p_eve": ev["close"].last(), "sec_eve": ev["secid"].last()})
    out = out.merge(eve, left_on="date", right_index=True, how="left")
    prev_p, prev_sec = out["p_eve"].shift(1), out["sec_eve"].shift(1)
    # В день смены фронтального контракта вчерашняя цена относится к другому
    # контракту: разница между ними - это сроки поставки, а не движение.
    # Такой день сигнала не даёт.
    same = prev_sec == out["secid"]
    out["p_open"] = prev_p.where(same)
    out["drift_pct"] = ((out["p_11"] / out["p_open"] - 1) * 100).where(same)
    return out.drop(columns=["p_eve", "sec_eve"])


def drift_history(asset: str, days: int = 150, mode: str = "morning",
                  cut_min: int = ICE_OPEN_HOUR * 60, require_finam: bool = False) -> pd.DataFrame:
    """Дневные дрейфы с инкрементальным кэшем.

    Дрейф за прошедший день не меняется никогда, поэтому пересчитывать всю
    историю на каждом запуске незачем. Полная загрузка 150 дней минуток по всем
    контрактам занимала около двух минут - за это время цена успевала уйти
    на полтора десятка тиков, и решение по бару 11:00 исполнялось бы уже по
    другой цене. Теперь качаем только недостающие дни.
    """
    sfx = ("" if mode == "morning" else "_eve") + \
        ("" if cut_min == ICE_OPEN_HOUR * 60 else f"_c{cut_min}")
    cache = ROOT_DATA / f"drift_v2{sfx}_{asset.lower()}.parquet"
    today = date.today()
    cached = pd.read_parquet(cache) if cache.exists() else pd.DataFrame()

    have = set(cached["date"].dt.date) if not cached.empty else set()
    need_from = today if have and max(have) >= today - timedelta(days=3) \
        else today - timedelta(days=days)

    # вечернему режиму нужен предыдущий торговый день, поэтому берём запас
    back = need_from if mode == "morning" else need_from - timedelta(days=7)
    fresh = daily_drift(_bars_between(asset, back, today, require_finam), mode, cut_min)
    if mode != "morning":
        fresh = fresh[fresh["date"].dt.date >= need_from]
        fresh = fresh[fresh["drift_pct"].notna() | ~fresh["date"].dt.date.isin(have)]
    if cached.empty:
        out = fresh
    else:
        out = (pd.concat([cached[~cached["date"].dt.date.isin(set(fresh["date"].dt.date))],
                          fresh], ignore_index=True)
               .sort_values("date").reset_index(drop=True))

    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        atomic_parquet(cache, out.tail(400))
    except OSError:
        pass
    return out


def _bars_between(asset: str, start: date, end: date, require_finam: bool = False) -> pd.DataFrame:
    """Минутки фронтального контракта за интервал."""
    frames = []
    for secid in _candidate_secids(asset, start - timedelta(days=5), end):
        df = iss.candles(secid, str(start - timedelta(days=5)), str(end + timedelta(days=1)), iss.M1)
        if not df.empty:
            frames.append(df)
    if not frames:
        raise RuntimeError(f"ISS не отдал свечи по контрактам {asset}")

    bars = pd.concat(frames, ignore_index=True)
    bars["date"] = bars["begin"].dt.normalize()
    out = causal_front_bars(bars)
    out = out[out["date"] >= pd.Timestamp(start)]
    return _today_from_finam(out, require_finam)


def compute(asset: str, bars: pd.DataFrame | None = None,
            as_of: date | None = None, mode: str = "morning",
            cut_min: int = ICE_OPEN_HOUR * 60, require_finam: bool = False) -> Signal:
    """Сигнал по инструменту на указанную дату (по умолчанию сегодня).

    mode="hybrid" - РАССВЕТ ГИБРИД (17.09.2026): z = среднее утреннего и
    вечернего z. Бэктест кофе: +89% Sharpe 2.82 против +67% 1.69 у утра и
    +75% 2.46 у вечера, лучше обоих в обеих половинах.
    """
    if mode == "hybrid":
        sm = compute(asset, bars, as_of, "morning", cut_min, require_finam)
        try:
            se = compute(asset, bars, as_of, "evening", cut_min, require_finam)
        except RuntimeError as e:
            raise RuntimeError(f"{asset}: гибрид без вечерней части - {e}") from e
        z = (sm.z + se.z) / 2
        if z > ENTRY_Z:
            side, why = -1, "выросло"
        elif z < -ENTRY_Z:
            side, why = 1, "упало"
        else:
            side, why = 0, "в пределах нормы"
        sm.reason = (f"{why}: z утра {sm.z:+.2f}, z с вечера {se.z:+.2f}, "
                     f"среднее {z:+.2f}")
        sm.z, sm.side, sm.mode = float(z), side, "hybrid"
        return sm

    # Если бары переданы явно (бэктест, догон пропусков) - считаем по ним.
    # Иначе берём инкрементальный кэш: он дозагружает только недостающие дни.
    drift = (daily_drift(bars, mode, cut_min) if bars is not None
             else drift_history(asset, mode=mode, cut_min=cut_min, require_finam=require_finam))

    as_of = as_of or date.today()
    rows = drift[drift["date"].dt.date == as_of]
    if rows.empty:
        raise RuntimeError(
            f"{asset}: нет данных за {as_of}. Торги не начались, выходной "
            f"или до 11:00 не было сделок."
        )
    today = rows.iloc[0]
    if pd.isna(today["drift_pct"]):
        raise RuntimeError(f"{asset}: {as_of} сменился фронтальный контракт, "
                           f"вечерний дрейф не определён")

    # Норма считается ТОЛЬКО по прошлым дням: включение сегодняшнего значения
    # в собственную нормировку сделало бы сигнал фиктивным.
    past = drift[drift["date"].dt.date < as_of]["drift_pct"].dropna().tail(LOOKBACK)
    if len(past) < MIN_HISTORY:
        raise RuntimeError(f"{asset}: мало истории ({len(past)} дней)")

    mean, std = past.mean(), past.std()
    z = (today["drift_pct"] - mean) / std if std > 0 else 0.0

    if z > ENTRY_Z:
        side, reason = -1, f"выросло на {z:+.2f} откл, ждём отката вниз"
    elif z < -ENTRY_Z:
        side, reason = 1, f"упало на {z:+.2f} откл, ждём отката вверх"
    else:
        side, reason = 0, f"движение в пределах нормы, |z| < {ENTRY_Z}"

    return Signal(
        asset=asset, date=str(as_of), symbol=str(today["secid"]),
        price_open=float(today["p_open"]), price_11=float(today["p_11"]),
        drift_pct=float(today["drift_pct"]),
        norm_mean=float(mean), norm_std=float(std), z=float(z),
        side=side, reason=reason, mode=mode,
    )
