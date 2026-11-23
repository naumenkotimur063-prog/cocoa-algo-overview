"""Улучшения работающих стратегий (20.09.2026).

Общая мысль. Цена какао на Мосбирже = цена ICE x курс. Ночью и утром ICE
закрыта, а курс (фьючерс Si) торгуется. Поэтому часть утреннего движения -
честная переоценка из-за рубля, а не шум. РАССВЕТ сейчас отыгрывает обратно
ВСЁ движение; логично отыгрывать только остаток после курса. То же для
вечера: после закрытия ICE движение, объяснённое курсом, откатываться не
обязано.

  I.   РАССВЕТ на очищенном дрейфе: z считается по (ln P_11 - ln P_откр)
       минус (ln Si_11 - ln Si_откр).
  II.  ЗАСАДА НА ЗАКАТЕ с валютным фильтром: налив засчитывается, только если
       курс НЕ объясняет движение (доля k от хода цены).
  III. ПОЛДЕНЬ с фильтром по ширине диапазона: узкий диапазон - чистый пробой
       (классическое условие ORB у Zarattini, Aziz).
  IV.  Пассивный вход утром по правилу ЗАКАТА (выход на цене постановки).

TRAIN - дни до 2026-01-01, TEST - 2026 год, один раз для финалистов.

    python scripts/research_improve2.py dawnfx | duskfx | noonw | morning

ИТОГИ 20.09.2026 (% на сделку после издержек):

  I.   ОТВЕРГНУТО на TRAIN. Очищенный от курса сигнал ХУЖЕ обычного:
       какао +0.302% против +0.490%, кофе +0.309% против +0.916%. Значит,
       движение, связанное с рублём, тоже откатывается, и вычитать его
       нельзя. Заодно померена связь: корреляция утреннего дрейфа какао с
       дрейфом курса +0.30, у кофе +0.07.
  II.  ОТВЕРГНУТО на TRAIN. Фильтр отсеивает единицы наливов (467 -> 453) и
       чуть ухудшает результат: курс за час вечером почти не двигается.
  III. НЕ ПОДТВЕРЖДЕНО. На TRAIN узкий диапазон помогал (+0.345% против
       +0.242%, t 2.0), на TEST мешает: -0.106% против +0.120%. Фильтр не
       берём, ПОЛДЕНЬ остаётся без него.
  IV.  ПОДТВЕРЖДЕНО СЛАБО, но на обоих инструментах. Пассивный вход 09:00-11:44
       по правилу ЗАКАТА:
         какао  TRAIN +0.229% (t 2.8)  TEST +0.096% (t 0.6)
         кофе   TRAIN +0.045% (t 0.5)  TEST +0.052% (t 0.4)
       Отступ 1.5 (справочно): какао TRAIN +0.529 -> TEST +0.154, кофе
       +0.339 -> -0.136. Корреляция с РАССВЕТОМ 0.08, сделок около 5 в день.
       Запущено тенью: scripts/dusk_live.py --morning.

Итого механизм "гасим всплеск на 1%, пока ICE закрыта" положителен на TEST
во всех четырёх сочетаниях: какао и кофе, вечер и утро.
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
from src import strategy  # noqa: E402

DAY0, COMM = R.DAY0, R.COMM
THR = strategy.ENTRY_Z


def day_frame(g: R.Grid, si: np.ndarray, cut: int = 11 * 60) -> pd.DataFrame:
    """Дневная таблица: цены открытия/среза/выхода и те же точки по курсу."""
    rows = []
    for d in range(len(g.days)):
        b = d * g.nm
        ft = N.first_trade(g, d)
        if ft is None or g.M[ft] >= cut:
            continue
        j = b + cut - DAY0 - 1                      # закрытие бара перед срезом
        e_close = b + R.LAST_EXIT - DAY0
        e_ice = b + g.ice_close[d] - DAY0 - 1
        # курс на сетке помечен минутой ПОСЛЕ своего бара, поэтому для
        # одновременности берём si на минуту правее цены какао
        px = dict(p_open=g.C[ft], p_cut=g.C[j], p_close=g.C[e_close], p_ice=g.C[e_ice],
                  si_open=si[ft + 1], si_cut=si[j + 1])
        if not np.isfinite(list(px.values())).all():
            continue
        rows.append({"d": d, "date": g.days[d], **px})
    t = pd.DataFrame(rows).set_index("d")
    t["drift"] = (np.log(t["p_cut"]) - np.log(t["p_open"])) * 100
    t["si_drift"] = (np.log(t["si_cut"]) - np.log(t["si_open"])) * 100
    t["drift_fx"] = t["drift"] - t["si_drift"]      # очищенный от курса дрейф
    return t


def zscore(x: pd.Series) -> pd.Series:
    past = x.shift(1)
    return (x - past.rolling(strategy.LOOKBACK, strategy.MIN_HISTORY).mean()) \
        / past.rolling(strategy.LOOKBACK, strategy.MIN_HISTORY).std()


def dawn_pnl(g: R.Grid, t: pd.DataFrame, zcol: str, days: np.ndarray,
             exit_col: str = "p_close") -> pd.DataFrame:
    spec = g.spec
    s = t[t.index.isin(days)].copy()
    s["z"] = t[zcol]
    s = s.dropna(subset=["z"])
    s["side"] = np.where(s["z"] > THR, -1, np.where(s["z"] < -THR, 1, 0))
    tr = s[s["side"] != 0].copy()
    tr["gross"] = tr["side"] * (tr[exit_col] / tr["p_cut"] - 1) * 100
    tr["net"] = tr["gross"] - tr["p_cut"].map(spec.cost_pct)
    tr["day"] = tr.index
    return tr


def dusk_fx(g: R.Grid, si: np.ndarray, days: np.ndarray, k: float, off: float = 1.0,
            hold: int = 600) -> pd.DataFrame:
    """ЗАСАДА НА ЗАКАТЕ с проверкой курса на момент налива.

    Заявка снимается, если к минуте перед наливом курс ушёл в ту же сторону
    больше чем на k x отступ: такое движение цены объяснено рублём.
    """
    def eve_slots(gg, dd):
        m0 = gg.ice_close[np.clip(gg.D, 0, None)]
        ok = (gg.M >= m0) & (gg.M < 23 * 60 + 30) & ((gg.M - m0) % 5 == 0) \
            & np.isin(gg.D, dd) & (gg.D >= 0)
        return np.nonzero(ok)[0]

    slots = eve_slots(g, days)
    cfg = dict(off=off, wait=60, hold=hold, tp=1.0, mode="fade", depth=2)
    tr = R.simulate(g, cfg, slots)
    if tr.empty or k is None:
        return tr
    r_si = (np.log(si[tr["fill"].to_numpy() - 1]) - np.log(si[tr["i"].to_numpy() - 1])) * 100
    move = np.where(tr["side"].to_numpy() < 0, 1.0, -1.0)     # продажа - цена ушла вверх
    keep = ~np.isnan(r_si) & (move * r_si < k * off)
    return tr[keep]


def noon_width(g: R.Grid, days: np.ndarray, lo_q: float | None, hi_q: float | None,
               ref: pd.Series | None = None) -> pd.DataFrame:
    """ПОЛДЕНЬ с фильтром по ширине диапазона (в долях от медианы прошлых 20 дней)."""
    tr = N.orb(g, days, 11 * 60 + 45, 60, 23 * 60 + 44, False)
    if tr.empty:
        return tr
    rng = []
    for d in tr["day"]:
        b = d * g.nm
        s0, s1 = b + 11 * 60 + 45 - DAY0, b + 12 * 60 + 45 - DAY0
        hi, lo = np.nanmax(g.H[s0:s1]), np.nanmin(g.L[s0:s1])
        rng.append((hi / lo - 1) * 100)
    tr = tr.assign(width=rng)
    med = tr["width"].shift(1).rolling(20, min_periods=10).median()
    tr = tr.assign(rel=tr["width"] / med).dropna(subset=["rel"])
    if lo_q is not None:
        tr = tr[tr["rel"] >= lo_q]
    if hi_q is not None:
        tr = tr[tr["rel"] <= hi_q]
    return tr


def morning_passive(g: R.Grid, days: np.ndarray, off: float, to: int = 11 * 60 + 44,
                    step: int = 5) -> pd.DataFrame:
    """Пассивный вход утром по правилу ЗАКАТА: заявки ±off%, выход на цене
    постановки или по рынку в конце окна."""
    ok = (g.M >= 9 * 60) & (g.M < to - 60) & ((g.M % step) == 0) & np.isin(g.D, days)
    slots = np.nonzero(ok)[0]
    cfg = dict(off=off, wait=60, hold=to - 9 * 60, tp=1.0, mode="fade", depth=2)
    return R.simulate(g, cfg, slots)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dawnfx"
    asset = sys.argv[2] if len(sys.argv) > 2 else "COCOA"
    per = sys.argv[3] if len(sys.argv) > 3 else "TRAIN"
    g = R.Grid(asset)
    days = N.periods(g)[per]
    pd.set_option("display.width", 250)
    rows = []
    if cmd == "dawnfx":
        si = N.si_series(g)
        t = day_frame(g, si)
        t["z"] = zscore(t["drift"])
        t["z_fx"] = zscore(t["drift_fx"])
        print(f"{asset} {per}: дней {len(t)}, корреляция дрейфа с курсом "
              f"{t['drift'].corr(t['si_drift']):+.3f}, дрейфа и очищенного "
              f"{t['drift'].corr(t['drift_fx']):+.3f}")
        for zcol in ("z", "z_fx"):
            for ex in ("p_close", "p_ice"):
                tr = dawn_pnl(g, t, zcol, days, ex)
                rows.append(N.stats(tr, dict(сигнал="обычный" if zcol == "z" else "без курса",
                                             выход="вечер" if ex == "p_close" else "ICE")))
    elif cmd == "duskfx":
        si = N.si_series(g)
        for k in (None, 1.0, 0.5, 0.25):
            tr = dusk_fx(g, si, days, k)
            rows.append(N.stats(tr, dict(фильтр_курса=k if k is not None else "нет")))
    elif cmd == "noonw":
        for lo, hi in ((None, None), (None, 0.8), (None, 1.0), (1.0, None), (0.5, 1.2)):
            tr = noon_width(g, days, lo, hi)
            rows.append(N.stats(tr, dict(ширина_от=lo, ширина_до=hi)))
    elif cmd == "morning":
        for off in (0.5, 0.8, 1.0, 1.5):
            for to in (11 * 60 + 44, 12 * 60 + 44):
                tr = morning_passive(g, days, off, to)
                rows.append(N.stats(tr, dict(отступ=off, выход=f"{to // 60}:{to % 60:02d}")))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
