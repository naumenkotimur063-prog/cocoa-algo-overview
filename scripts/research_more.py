"""Ещё четыре стратегии, второй круг поиска (20.09.2026).

Идеи выбраны по механизму, а не перебором, и каждая проверяется на TRAIN
(дни до 2026-01-01); TEST (2026) открывается один раз и только для заранее
названного финалиста.

  E. ВАЛЮТНОЕ ЗАПАЗДЫВАНИЕ. Цена какао на Мосбирже - это цена ICE, умноженная
     на курс. Курс торгуется на том же FORTS (Si) и живёт своей жизнью, в том
     числе утром, когда ICE закрыта. Если Si ушёл, а какао ещё нет - какао
     должно догнать. Тот же механизм запаздывания, что и с ICE, но по второму
     сомножителю.
  F. УТРЕННИЙ РАЗРЫВ. С закрытия вечерней сессии до первой сделки утром ICE
     не работает, значит новой информации о справедливой цене нет. Разрыв
     цены на открытии - шум, и он должен откатываться. Это РАССВЕТ, но с
     точкой отсчёта в самом открытии, а не в 11:00.
  G. РАЗВОРОТ КОНЦА ДНЯ. После закрытия ICE рынок остаётся без ориентира;
     вечернее движение может откатываться к цене закрытия ICE. Проверяем
     вход в 23:14 против хода вечера с выходом в 23:44.
  H. ПАРА КАКАО-КОФЕ. Оба - софты с ICE, пересчитанные одним курсом. Их
     отношение должно быть устойчивым: расхождение внутри дня - повод
     торговать тот из двух, который убежал.

    python scripts/research_more.py fx | gap | eod | pair

ИТОГИ 20.09.2026 (% на сделку после издержек):

  E. Валютное запаздывание. Механизм виден: до издержек до +0.145% (утро,
     k=10, порог 0.5%), но после издержек 0.10% остаётся +0.047% при t 1.2-1.6.
     Как и с ICE, задержка в минуту съедает почти всё. ОТВЕРГНУТО на TRAIN.
  F. Утренний разрыв. На TRAIN выглядел лучшей находкой обоих кругов: какао,
     порог 0.6%, выход 11:44 - +0.465% (t 3.30, 21 сделка), торговля по ходу
     разрыва симметрично убыточна. Но: у кофе тот же вариант на TRAIN уже в
     минусе (-0.103%), а на TEST какао при пороге 0.3% даёт -0.356% (t -2.02),
     при пороге 0.6% +0.044% на 15 сделках, кофе +0.063% на 10.
     НЕ ПОДТВЕРЖДЕНО: эффект на TRAIN был малой выборкой.
  G. Разворот конца дня: лучшее +0.118% при t 1.35 и 36 сделках, остальное в
     минусе; торговля по ходу вечера убыточна во всех вариантах.
     ОТВЕРГНУТО на TRAIN.
  H. Пара какао-кофе: до издержек около нуля во всех 27 сочетаниях.
     ОТВЕРГНУТО на TRAIN.

Общий счёт двух кругов: из восьми механизмов отложенную проверку прошёл один
(вечерняя ЗАСАДА, scripts/dusk_live.py) и один прошёл слабо (ПОЛДЕНЬ,
scripts/noon_live.py). Оба с 20.09 работают тенью на сервере.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import research_ambush_improve as R  # noqa: E402
import research_new_ideas as N  # noqa: E402

DAY0, COMM = R.DAY0, R.COMM


def lead_generic(g: R.Grid, leader: np.ndarray, days: np.ndarray, k: int, gap: float,
                 hold: int, m0: int, m1: int, ratio: float = 1.0) -> pd.DataFrame:
    """Вход по рынку в сторону расхождения с ведущим рядом за k минут.

    ratio - во сколько раз движение ведущего переносится в наш инструмент
    (для курса 1:1, потому что цена = ICE x курс).
    """
    C, O, tick = g.C, g.O, g.spec.tick
    i = np.nonzero((g.M >= m0) & (g.M < m1 - hold - 1) & np.isin(g.D, days) & g.traded)[0]
    i = i[g.D[i - k] == g.D[i]]
    d = ((np.log(leader[i]) - np.log(leader[i - k])) * ratio
         - (np.log(C[i]) - np.log(C[i - k]))) * 100
    ok = np.isfinite(d) & (np.abs(d) >= gap)
    i, d = i[ok], d[ok]
    if not len(i):
        return pd.DataFrame(columns=["i", "day", "side", "exit_i", "gross", "net"])
    side = np.sign(d).astype(int)
    entry = O[i + 1] + side * tick
    t_exit = np.minimum(i + 1 + hold, g.D[i] * g.nm + (R.LAST_EXIT - DAY0))
    gross = side * (O[t_exit] / entry - 1) * 100
    return pd.DataFrame({"i": i, "day": g.D[i], "side": side, "exit_i": t_exit,
                         "gross": gross, "net": gross - 2 * COMM - tick / entry * 100})


def morning_gap(g: R.Grid, days: np.ndarray, thr: float, hold_to: int,
                mode: str = "fade") -> pd.DataFrame:
    """Разрыв между закрытием вечера и первой сделкой утра."""
    rows, tick = [], g.spec.tick
    for d in days:
        if d == 0:
            continue
        prev = g.C[(d - 1) * g.nm + (R.LAST_EXIT - DAY0)]
        ft = N.first_trade(g, d)
        if ft is None or not np.isfinite(prev):
            continue
        px = g.C[ft]
        gap = (px / prev - 1) * 100
        if abs(gap) < thr or g.M[ft] >= hold_to:
            continue
        side = -int(np.sign(gap)) if mode == "fade" else int(np.sign(gap))
        entry = g.O[ft + 1] + side * tick if g.traded[ft + 1] else px + side * tick
        e = d * g.nm + (hold_to - DAY0)
        gross = side * (g.O[e] / entry - 1) * 100
        rows.append({"i": ft, "day": d, "side": side, "gap": gap, "exit_i": e,
                     "gross": gross, "net": gross - 2 * COMM - tick / entry * 100})
    return pd.DataFrame(rows)


def eod_reversal(g: R.Grid, days: np.ndarray, start: int, thr: float,
                 mode: str = "fade") -> pd.DataFrame:
    """Вход в start против (или по) хода вечера от закрытия ICE, выход 23:44."""
    rows, tick = [], g.spec.tick
    for d in days:
        b = d * g.nm
        ic = b + g.ice_close[d] - DAY0
        s = b + start - DAY0
        e = b + R.LAST_EXIT - DAY0
        if not (np.isfinite(g.C[ic]) and np.isfinite(g.C[s]) and g.traded[s]):
            continue
        move = (g.C[s] / g.C[ic] - 1) * 100
        if abs(move) < thr:
            continue
        side = -int(np.sign(move)) if mode == "fade" else int(np.sign(move))
        entry = g.O[s + 1] + side * tick
        gross = side * (g.O[e] / entry - 1) * 100
        rows.append({"i": s, "day": d, "side": side, "move": move, "exit_i": e,
                     "gross": gross, "net": gross - 2 * COMM - tick / entry * 100})
    return pd.DataFrame(rows)


def pair_spread(gc: R.Grid, gk: R.Grid, days: np.ndarray, win: int, thr: float,
                hold: int, m0: int = 705, m1: int = 1230) -> pd.DataFrame:
    """Расхождение какао и кофе: торгуем какао против перекоса спреда.

    Спред = ln(какао) - ln(кофе), перекос = спред минус его среднее за win
    минут. Кофе не трогаем: две ноги удвоили бы издержки.
    """
    n = len(gc.C)
    # у какао и кофе разные календари: кофе выравниваем по ДАТАМ, а не по позиции
    pos = pd.Index(gk.days).get_indexer(gc.days)
    kc = np.full(n, np.nan)
    kt = np.zeros(n, bool)
    for a, b in enumerate(pos):
        if b < 0:
            continue
        kc[a * gc.nm:(a + 1) * gc.nm] = gk.C[b * gk.nm:(b + 1) * gk.nm]
        kt[a * gc.nm:(a + 1) * gc.nm] = gk.traded[b * gk.nm:(b + 1) * gk.nm]
    sp = np.log(gc.C[:n]) - np.log(kc)
    norm = pd.Series(sp).rolling(win, min_periods=win // 2).mean().to_numpy()
    dev = (sp - norm) * 100
    same = np.concatenate([gc.D[win:n] == gc.D[:n - win], np.zeros(win, bool)])
    dev[~np.roll(same, win)] = np.nan
    tick = gc.spec.tick
    i = np.nonzero((gc.M[:n] >= m0) & (gc.M[:n] < m1 - hold - 1) & np.isin(gc.D[:n], days)
                   & gc.traded[:n] & kt & np.isfinite(dev) & (np.abs(dev) >= thr))[0]
    if not len(i):
        return pd.DataFrame(columns=["i", "day", "side", "exit_i", "gross", "net"])
    side = -np.sign(dev[i]).astype(int)
    entry = gc.O[i + 1] + side * tick
    t_exit = np.minimum(i + 1 + hold, gc.D[i] * gc.nm + (R.LAST_EXIT - DAY0))
    gross = side * (gc.O[t_exit] / entry - 1) * 100
    return pd.DataFrame({"i": i, "day": gc.D[i], "side": side, "dev": dev[i],
                         "exit_i": t_exit, "gross": gross,
                         "net": gross - 2 * COMM - tick / entry * 100})


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fx"
    asset = sys.argv[2] if len(sys.argv) > 2 else "COCOA"
    per_name = sys.argv[3] if len(sys.argv) > 3 else "TRAIN"
    g = R.Grid(asset)
    days = N.periods(g)[per_name]
    pd.set_option("display.width", 250)
    rows = []
    if cmd == "fx":
        si = N.si_series(g)
        for wnd, (m0, m1) in (("утро до ICE", (600, 705)), ("день с ICE", (705, 1230)),
                              ("вечер", (1230, 1420))):
            for k in (10, 30, 60):
                for gap in (0.2, 0.3, 0.5):
                    for hold in (30, 60):
                        tr = N.sequential(lead_generic(g, si, days, k, gap, hold, m0, m1))
                        rows.append(N.stats(tr, dict(окно=wnd, k=k, порог=gap, удерж=hold)))
    elif cmd == "gap":
        for mode in ("fade", "follow"):
            for thr in (0.3, 0.6, 1.0):
                for to in (11 * 60 + 44, 12 * 60 + 44, 20 * 60 + 29):
                    tr = morning_gap(g, days, thr, to, mode)
                    rows.append(N.stats(tr, dict(режим=mode, порог=thr,
                                                 выход=f"{to // 60}:{to % 60:02d}")))
    elif cmd == "eod":
        for mode in ("fade", "follow"):
            for start in (22 * 60 + 44, 23 * 60 + 14, 23 * 60 + 29):
                for thr in (0.0, 0.3, 0.6):
                    tr = eod_reversal(g, days, start, thr, mode)
                    rows.append(N.stats(tr, dict(режим=mode,
                                                 вход=f"{start // 60}:{start % 60:02d}", порог=thr)))
    elif cmd == "pair":
        gk = R.Grid("COFFEE")
        for win in (60, 120, 240):
            for thr in (0.3, 0.5, 0.8):
                for hold in (30, 60, 120):
                    tr = N.sequential(pair_spread(g, gk, days, win, thr, hold))
                    rows.append(N.stats(tr, dict(окно=win, порог=thr, удерж=hold)))
    print(f"{asset} {per_name}: {cmd}")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
