"""Проверка: правильно ли выбран контракт и верна ли оценка ликвидности.

Два сомнения, которые надо закрыть:

  1. ПОЛНОТА ПЕРЕБОРА. Коды ищутся перебором <префикс><месяц><год>, где префикс
     берётся из живого контракта. Если часть контрактов не нашлась, история
     неполная и фронтальный контракт мог быть выбран неверно.

  2. ОЦЕНКА ЛИКВИДНОСТИ ПО ОДНОМУ ДНЮ. Обороты в discover_instruments.py взяты
     из VALTODAY - это один конкретный день. Всплеск или затишье исказили бы
     вывод о том, что торгуемо.

ВАЖНО: ISS не заполняет поле value для срочного рынка, оно всегда 0. Оборот
считаем сами: объём в контрактах умножаем на цену и на номинал одного пункта.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import iss  # noqa: E402

CACHE = ROOT / "data" / "cache"
MONTH_CODES = "FGHJKMNQUVXZ"
START, END = "2024-09-01", "2027-12-31"

# Стоимость одного пункта цены в рублях на контракт - из спецификаций Мосбиржи.
# Нужна, чтобы перевести объём в контрактах в рублёвый оборот.
POINT_VALUE = {
    "COCOA": 10.0,      # котировка руб/кг, лот 10 кг
    "COFFEE": 861.91,   # шаг 0.001 стоит 0.86191 руб -> 1.0 пункта = 861.91 руб
    "SUGR": 86.0,       # оценочно, уточняется по факту
    "ORANGE": 861.91,   # как у кофе: USD за фунт, лот 10 фунтов
}


def codes_with_days(asset: str) -> tuple[str, list[tuple[str, int]]]:
    live = iss.live_contracts(asset)
    prefix = live["SECID"].iloc[0][:-2]
    rows = []
    for y in "4567":
        for m in MONTH_CODES:
            secid = f"{prefix}{m}{y}"
            d1 = iss.candles(secid, START, END, iss.D1)
            if not d1.empty:
                rows.append((secid, len(d1)))
    return prefix, rows


def turnover(bars: pd.DataFrame, asset: str) -> pd.Series:
    """Дневной оборот в рублях: контракты * цена * стоимость пункта."""
    pv = POINT_VALUE.get(asset, 1.0)
    val = bars["volume"] * bars["close"] * pv
    return val.groupby(bars["date"]).sum()


if __name__ == "__main__":
    assets = sys.argv[1:] or ["COCOA", "COFFEE", "SUGR", "ORANGE"]

    print("=" * 78)
    print("1. ПОЛНОТА ПЕРЕБОРА КОНТРАКТОВ")
    print("=" * 78)
    codes = {}
    for asset in assets:
        live = iss.live_contracts(asset)
        prefixes = {s[:-2] for s in live["SECID"]}
        prefix, rows = codes_with_days(asset)
        codes[asset] = rows
        print(f"\n{asset}: префикс «{prefix}», живых {len(live)} "
              f"({', '.join(live['SECID'])})")
        if len(prefixes) > 1:
            print(f"  ВНИМАНИЕ: разные префиксы у живых контрактов: {prefixes}")
        print(f"  найдено за историю: {len(rows)} контрактов")
        print("  " + ", ".join(f"{s}({d})" for s, d in rows))

    print("\n" + "=" * 78)
    print("2. СРЕДНИЙ ОБОРОТ ПО ВСЕЙ ИСТОРИИ (а не за один день)")
    print("=" * 78)
    print(f"{'актив':>8} {'дней':>6} {'средний/день':>16} {'медиана':>14} "
          f"{'10-й перц.':>14} {'контрактов/день':>18}")
    print("-" * 80)
    for asset in assets:
        f = CACHE / f"{asset}_m10.parquet"
        if not f.exists():
            print(f"{asset:>8}   нет в кэше")
            continue
        bars = pd.read_parquet(f)
        t = turnover(bars, asset)
        cnt = bars.groupby("date")["volume"].sum()
        print(f"{asset:>8} {len(t):>6} {t.mean() / 1e6:>12,.0f} млн "
              f"{t.median() / 1e6:>10,.0f} млн {t.quantile(0.1) / 1e6:>10,.0f} млн "
              f"{cnt.mean():>18,.0f}")

    print("\n" + "=" * 78)
    print("3. ПРАВИЛЬНО ЛИ ВЫБРАН ФРОНТАЛЬНЫЙ КОНТРАКТ")
    print("=" * 78)
    print("Доля объёма выбранного контракта от объёма ВСЕХ контрактов актива")
    print("в тот же день. Близко к 100% - выбран действительно самый ликвидный.\n")

    for asset in assets:
        f = CACHE / f"{asset}_m10.parquet"
        if not f.exists():
            continue
        chosen = pd.read_parquet(f)
        chosen_vol = chosen.groupby("date")["volume"].sum()

        frames = []
        for secid, _ in codes[asset]:
            d1 = iss.candles(secid, START, END, iss.D1)
            if not d1.empty:
                frames.append(d1[["begin", "volume"]])
        allv = pd.concat(frames).groupby("begin")["volume"].sum()

        share = (chosen_vol / allv.reindex(chosen_vol.index)).dropna() * 100
        bad = share[share < 60]
        flag = "ОК" if share.median() > 90 else "ПРОВЕРИТЬ"
        print(f"{asset:>8}: медиана {share.median():5.1f}%, минимум {share.min():5.1f}%, "
              f"дней ниже 60%: {len(bad):>3}   {flag}")
        if len(bad):
            print(f"          худшие дни: "
                  + ", ".join(f"{d:%Y-%m-%d}({v:.0f}%)"
                              for d, v in bad.nsmallest(3).items()))
