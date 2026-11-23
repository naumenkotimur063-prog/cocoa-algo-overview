"""Работает ли "тишина" на других инструментах FORTS (20.09.2026).

Механизм, найденный на какао и кофе: пока ведущая биржа закрыта, резкий уход
цены на Мосбирже - шум, и он откатывается. Если это правда, механизм не про
какао, а про ЧАСЫ, и должен работать всюду, где есть иностранная ведущая
биржа, и НЕ работать там, где её нет.

Предсказание (записано до запуска):
  SUGAR, ORANGE - ведущая ICE, как у какао: в "тихих" окнах плюс;
  GOLD          - COMEX торгуется почти круглосуточно, тихого окна нет: слабо;
  SBRF, MIX     - ведущей биржи нет вообще: эффекта быть не должно.

Правило НЕ подбирается: отступ 1.0%, ожидание 60 минут, выход на цене
постановки, налив - проход уровня на 2 тика. Ровно то, что уже работает на
какао и кофе. Показаны обе половины (2025 и 2026) - для нового инструмента
это данные вне выборки целиком.

Издержки: комиссия 0.042% номинала за сторону (замер по счёту Финама) плюс
полтика при выходе по рынку. Шаг цены берётся по каждому инструменту свой.

    python scripts/research_other.py

ИТОГИ 20.09.2026 (% на сделку после издержек, 2025 / 2026):

  какао   до открытия ICE +0.220 / +0.090   при открытой -0.083 / -0.303
          после закрытия  +0.291 / +0.068
  кофе    до открытия     +0.043 / +0.117   при открытой +0.071 / -0.062
          после закрытия  +0.375 / +0.621
  сок     до открытия     +0.237 / +0.297   при открытой -0.251 / -0.385
          после закрытия  +0.000 / +0.026
  сахар   до открытия     -0.438 / -0.472   при открытой -0.044 / -0.102
          после закрытия  -0.309 / +0.057
  золото  утро -0.190 / -0.349, день -0.172 / -0.084, вечер +0.072 / +0.201

Сок подтверждает механизм на третьем инструменте: в тишине плюс в оба года,
при открытой ICE минус. У сока шаг цены 0.054% против 0.019% у какао, поэтому
его "проход 2 тика" строже; при равной в процентах глубине эффект такой же.
Сахар - против, но на нём 16 баров в день и 8 контрактов в минуту: симуляции
налива там верить нельзя. Золото (ведущая биржа почти круглосуточна) ведёт
себя как контроль - устойчивого плюса нет.

ДНИ, КОГДА ВЕДУЩАЯ БИРЖА МОЛЧИТ ВЕСЬ ДЕНЬ (выходные сессии Мосбиржи и
праздники в США): правило работает ВЕСЬ ДЕНЬ.
  какао  105 дней: +0.420% на сделку (t 3.17); 2025 +0.344, 2026 +0.514
  кофе    98 дней: +0.302% (t 1.40); 2025 +0.350
Из них 87 - суббота и воскресенье: Мосбиржа проводит выходные сессии, объём
3% от будних, но это 20 тыс. контрактов в день по какао. Поэтому утренняя
тень с 20.09 работает ежедневно и в тихий день не закрывается в 11:44,
а идёт до 23:44 (scripts/dusk_live.py --morning).

ОПОРА В ЛИТЕРАТУРЕ. French, Roll (JFE 1986): дисперсия в часы торгов много
выше, чем вне их, и часть её - ошибки ценообразования, а не информация.
Наш коэффициент дисперсии VR(60) по сделочным минутам:
  какао  утро 0.434  день 0.776  вечер 0.366
  кофе   утро 0.412  день 0.642  вечер 0.223
Ниже единицы - откат. В тихие часы откат вдвое сильнее, чем при открытой ICE.
Часть разрыва даёт скачок между ценами покупки и продажи, он крупнее в
тонком рынке.

НЕ ПОДТВЕРДИЛОСЬ: асимметрия "падения откатываются сильнее" (утром лучше
продажи, вечером покупки - знак не устойчив); плавающий отступ по
волатильности (хуже фиксированного 1%); концентрация эффекта в тонких
сделках (её нет - и это хорошо для исполнимости).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.specs import SPECS, Spec  # noqa: E402

# Часы ведущей биржи в НЬЮ-ЙОРКСКОМ времени: у каждого товара свои.
# ICE: какао/кофе 04:45-13:30, сахар-сырец 03:30-13:00, апельсиновый сок
# 08:00-14:00. Пересчитываем в московские минуты по каждому дню - тогда
# летнее/зимнее время учитывается само.
LEADER_NY = {"COCOA": (4 * 60 + 45, 13 * 60 + 30), "COFFEE": (4 * 60 + 45, 13 * 60 + 30),
             "SUGAR": (3 * 60 + 30, 13 * 60), "ORANGE": (8 * 60, 14 * 60)}
MOEX_OPEN, MOEX_LAST = 9 * 60, 23 * 60 + 30
LEADER = {"SUGAR": "ICE (сахар-сырец)", "ORANGE": "ICE (апельс. сок)",
          "GOLD": "COMEX, почти круглосуточно", "SBRF": "нет, внутренний",
          "MIX": "нет, внутренний", "COCOA": "ICE", "COFFEE": "ICE"}


def ny_to_msk(d, ny_minute: int) -> int:
    """Нью-йоркская минута суток -> московская для конкретной даты."""
    from datetime import datetime, time
    from zoneinfo import ZoneInfo
    t = datetime.combine(d, time(ny_minute // 60, ny_minute % 60),
                         tzinfo=ZoneInfo("America/New_York")).astimezone(ZoneInfo("Europe/Moscow"))
    return t.hour * 60 + t.minute


def register(asset: str) -> None:
    """Добавить инструмент в SPECS по данным ISS (шаг цены и его стоимость)."""
    if asset in SPECS:
        return
    r = requests.get("https://iss.moex.com/iss/engines/futures/markets/forts/securities.json",
                     params={"iss.meta": "off",
                             "securities.columns": "SECID,ASSETCODE,MINSTEP,STEPPRICE"},
                     timeout=30).json()["securities"]
    df = pd.DataFrame(r["data"], columns=r["columns"])
    df = df[df["ASSETCODE"] == asset]
    if df.empty:
        raise RuntimeError(f"{asset}: нет действующих контрактов")
    tick = float(df.iloc[0]["MINSTEP"])
    step = float(df.iloc[0]["STEPPRICE"])
    SPECS[asset] = Spec(asset, asset.lower(), asset[:2], point_value=step / tick,
                        tick=tick, margin=0.0)


if __name__ == "__main__":
    assets = sys.argv[1:] or ["COCOA", "COFFEE", "SUGAR", "ORANGE", "GOLD", "SBRF", "MIX"]
    for a in assets:
        register(a)
    import research_ambush_improve as R          # noqa: E402  (после register)
    import research_new_ideas as N               # noqa: E402

    rows = []
    for asset in assets:
        path = ROOT / "data" / "cache" / f"{asset}_m1_front_ext.parquet"
        if not path.exists():
            print(f"{asset}: нет данных, пропуск")
            continue
        g = R.Grid(asset)
        per = N.periods(g)
        lead = LEADER_NY.get(asset)
        if lead is None:                       # ведущей биржи нет - делим сутки пополам
            wins = {"утро 09:00-14:00": (MOEX_OPEN, 14 * 60),
                    "день 14:00-20:30": (14 * 60, 20 * 60 + 30),
                    "вечер 20:30-23:30": (20 * 60 + 30, MOEX_LAST)}
        else:
            # границы считаем на КАЖДЫЙ день: летом и зимой они разные
            opd = np.array([ny_to_msk(d.date(), lead[0]) for d in g.days])
            cld = np.array([ny_to_msk(d.date(), lead[1]) for d in g.days])
            o, c = int(np.median(opd)), int(np.median(cld))
            wins = {f"до открытия ~{o // 60}:{o % 60:02d}": (None, "open"),
                    f"ведущая открыта ~{o // 60}:{o % 60:02d}-{c // 60}:{c % 60:02d}": ("open", "close"),
                    f"после закрытия ~{c // 60}:{c % 60:02d}": ("close", None)}
        for wname, (m0, m1) in wins.items():
            if isinstance(m0, int) and isinstance(m1, int) and m1 - m0 < 70:
                continue
            for pname in ("2025", "2026"):
                days = per["TRAIN" if pname == "2025" else "TEST"]
                if not len(days):
                    continue
                dd = np.clip(g.D, 0, None)
                def bound(v, default):
                    if v is None:
                        return default
                    if isinstance(v, int):
                        return v
                    return opd[dd] if v == "open" else cld[dd]

                lo, hi = bound(m0, MOEX_OPEN), bound(m1, MOEX_LAST)
                mask = ((g.M >= lo) & (g.M < np.asarray(hi) - 60) & np.isin(g.D, days)
                        & (g.D >= 0) & (g.M % 5 == 0) & (g.M >= R.DAY0 + 61))
                slots = np.nonzero(mask)[0]
                hold = int(np.median(np.asarray(hi) - np.asarray(lo))) if not isinstance(hi, int)                     or not isinstance(lo, int) else hi - lo
                if len(slots) < 20:
                    continue
                tr = R.simulate(g, dict(off=1.0, wait=60, hold=max(hold, 70), tp=1.0,
                                        mode="fade", depth=2), slots)
                s = R.summarize(tr, len(days))
                rows.append({"инструмент": asset, "ведущая": LEADER.get(asset, "?"),
                             "окно": wname, "период": pname, "дней": len(days),
                             "тик_%": round(g.spec.tick / np.nanmedian(g.C) * 100, 4),
                             "сделок": s.get("n"), "до_изд": s.get("gross"),
                             "net": s.get("net"), "t": s.get("t_day"), "win": s.get("win")})
    pd.set_option("display.width", 260)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "backtest_all" / "other_assets.csv", index=False)
    print(out.round(3).to_string(index=False))
