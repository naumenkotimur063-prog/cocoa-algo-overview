"""Новые стратегии из литературы, проверка на наших данных (19-20.09.2026).

Механизмы взяты не из перебора, а из опубликованных работ, и подобраны под
наш случай: один инструмент, минутные бары, ведущая биржа ICE, валютная
составляющая через Si, торговля только внутри дня.

  A. ЗАПАЗДЫВАНИЕ ЗА ВЕДУЩЕЙ БИРЖЕЙ (lead-lag / stale prices). ICE ведёт,
     Мосбиржа повторяет. Если за k минут ICE ушла, а Мосбиржа нет - входим
     по рынку в сторону расхождения. Литература: Kearns/Hasbrouck о ведущих
     рынках, "The profitability of lead-lag arbitrage at high frequency"
     (Int. J. Forecasting, 2023); для пары спот-фьючерс FTSE-100 -
     Brooks, Rew, Ritson (2001).
  B. ВНУТРИДНЕВНОЙ МОМЕНТУМ. Gao, Han, Li, Zhou, "Market Intraday Momentum",
     JFE 2018: первые полчаса предсказывают последние полчаса. У нас две
     опорные точки - открытие в 07:00 и открытие ICE в 11:45.
  C. ПРОБОЙ ОТКРЫТИЯ (ORB). Zarattini, Aziz (2023). Диапазон первых N минут
     сессии, вход на пробой, стоп за противоположной границей.
  D. ОТКЛОНЕНИЕ ОТ СПРАВЕДЛИВОЙ ЦЕНЫ. Базис ln(MOEX) - ln(ICE x курс) уходит
     и возвращается; торгуем уровень, а не короткое движение. Это наш
     РАССВЕТ ДО СХОЖДЕНИЯ, но как самостоятельный вход в любое время дня.

Везде: TRAIN - дни до 2026-01-01, TEST - 2026 год, открывается один раз для
заранее выбранных финалистов. Издержки те же: 0.042% номинала за сторону
плюс полтика за каждую сторону по рынку.

    python scripts/research_new_ideas.py lead        A
    python scripts/research_new_ideas.py momentum    B
    python scripts/research_new_ideas.py orb         C
    python scripts/research_new_ideas.py basis       D

ИТОГИ 20.09.2026 (% на сделку после издержек):

  A. Механизм есть, денег нет. Валовая растёт с размером расхождения, но
     упирается в потолок +0.089% при издержках 0.104% (вход и выход по
     рынку, тик какао = 0.02%). Мы опаздываем на целую минуту - именно это
     и описывает литература: запаздывание снимают те, кто быстрее.
     ОТВЕРГНУТО на TRAIN.
  B. Все 27 сочетаний окон в минусе после издержек (лучшее -0.025%).
     Утренние окна привязаны к первой сделке дня: по какао торги реально
     начинаются в среднем в 08:59, а не в 07:00. ОТВЕРГНУТО на TRAIN.
  C. Диапазон 11:45-12:45 (первый час ICE), вход по рынку на пробой, без
     стопа, выход в 23:44: TRAIN +0.236% (t 1.79, 352 сделки),
     TEST +0.124% (t 0.70, 233 сделки, кварталы +35.3 / -14.1 / +7.7%).
     Кофе на TRAIN в минусе. Корреляция дневных итогов с РАССВЕТОМ 0.20,
     и зарабатывает в основном в дни, когда РАССВЕТ вне рынка (+0.367%
     против +0.068%). СЛАБО ПОДТВЕРЖДЕНО: знак тот же, значимости нет.
  D. Вход по рынку: валовая +0.02..+0.06% против издержек 0.10% - ОТВЕРГНУТО.
     Пассивный вариант (лимитка ЗАСАДЫ, сторону выбирает отклонение):
     лучшее +0.037% при t 0.85 - тоже отвергнуто, TEST не тратился.

Данные, добытые ради этой проверки: data/cache/ice_cc_m1_full.parquet
(минутки ICE с 09.2024, Финам) и data/cache/si_m1_full.parquet (минутки
фронтального Si, ISS, бесплатно).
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

SPLIT = R.SPLIT
COMM = R.COMM
DAY0 = R.DAY0


def periods(g: R.Grid) -> dict:
    return {"TRAIN": np.nonzero(g.days < SPLIT)[0], "TEST": np.nonzero(g.days >= SPLIT)[0]}


def stats(tr: pd.DataFrame, extra: dict) -> dict:
    if len(tr) < 20:
        return {**extra, "n": len(tr)}
    per_day = tr.groupby("day")["net"].sum()
    t = per_day.mean() / (per_day.std(ddof=1) / np.sqrt(len(per_day))) if len(per_day) > 2 else np.nan
    return {**extra, "n": len(tr), "дней": tr["day"].nunique(), "до_изд": tr["gross"].mean(),
            "net": tr["net"].mean(), "итог": tr["net"].sum(), "t": t, "win": (tr["net"] > 0).mean() * 100}


def sequential(tr: pd.DataFrame) -> pd.DataFrame:
    """Одна позиция за раз: сигналы, пришедшие во время сделки, пропускаем."""
    keep, busy = [], -1
    for ix, r in zip(tr.index, tr.itertuples(index=False)):
        if r.i < busy:
            continue
        keep.append(ix)
        busy = r.exit_i
    return tr.loc[keep]


# --------------------------------------------------------------------------
# A. запаздывание за ICE
# --------------------------------------------------------------------------

def lead_lag(g: R.Grid, days: np.ndarray, k: int = 10, gap: float = 0.3,
             hold: int = 30, target: float | None = 1.0, m0: int = 705,
             m1: int = 1230) -> pd.DataFrame:
    """Вход по рынку в сторону расхождения Мосбиржи с ICE за последние k минут.

    Сигнал на минуте i виден только по закрытым барам: ICE - бар i-1 (он уже
    сдвинут на минуту вперёд в Grid.ice), Мосбиржа - close[i]. Вход по open
    следующей минуты, то есть с задержкой в целую минуту.
    target - доля расхождения, при закрытии которой выходим (None - только
    по времени).
    """
    ice, C, O = g.ice(), g.C, g.O
    tick = g.spec.tick
    i = np.nonzero((g.M >= m0) & (g.M < m1 - hold - 1) & np.isin(g.D, days) & g.traded)[0]
    i = i[(g.D[i - k] == g.D[i])]
    r_ice = (np.log(ice[i]) - np.log(ice[i - k])) * 100
    r_mx = (np.log(C[i]) - np.log(C[i - k])) * 100
    d = r_ice - r_mx
    ok = np.isfinite(d) & (np.abs(d) >= gap)
    i, d = i[ok], d[ok]
    side = np.sign(d).astype(int)
    entry = O[i + 1] + side * tick                      # вход по рынку, на тик хуже
    t_exit = np.minimum(i + 1 + hold, g.D[i] * g.nm + (R.LAST_EXIT - DAY0))
    exit_px = O[t_exit].copy()
    how = np.full(len(i), "time", dtype=object)
    if target is not None:
        # цель: Мосбиржа прошла target-долю расхождения
        tgt = entry * (1 + side * np.abs(d) * target / 100)
        H = np.array([np.max(g.H[a + 1:b + 1]) if b > a else np.nan for a, b in zip(i, t_exit)])
        L = np.array([np.min(g.L[a + 1:b + 1]) if b > a else np.nan for a, b in zip(i, t_exit)])
        hit = np.where(side > 0, H >= tgt, L <= tgt)
        exit_px = np.where(hit, tgt, exit_px)
        how = np.where(hit, "target", "time")
    gross = side * (exit_px / entry - 1) * 100
    cost = 2 * COMM + (0.5 + 0.5) * tick / entry * 100
    return pd.DataFrame({"i": i, "day": g.D[i], "m": g.M[i], "side": side, "gap": d,
                         "exit_i": t_exit, "how": how, "gross": gross, "net": gross - cost})


# --------------------------------------------------------------------------
# B. внутридневной моментум (Gao, Han, Li, Zhou 2018)
# --------------------------------------------------------------------------

def intraday_momentum(g: R.Grid, days: np.ndarray, first: tuple[int, int],
                      last: tuple[int, int], thr: float = 0.0) -> pd.DataFrame:
    """Знак доходности первого окна задаёт сторону в последнем окне дня."""
    rows = []
    for d in days:
        b = d * g.nm
        if first[0] < 0:                       # от первой сделки дня
            ft = first_trade(g, d)
            if ft is None:
                continue
            f0, f1 = ft, ft - first[0]         # first = (-1, длительность)
        else:
            f0, f1 = b + first[0] - DAY0, b + first[1] - DAY0
        l0, l1 = b + last[0] - DAY0, b + last[1] - DAY0
        px = [g.C[f0], g.C[f1], g.O[l0], g.C[l1]]
        if not np.all(np.isfinite(px)) or not g.traded[l0 - 1] or not g.traded[f1]:
            continue
        r1 = (px[1] / px[0] - 1) * 100
        if abs(r1) <= thr:
            continue
        side = int(np.sign(r1))
        tick = g.spec.tick
        entry = px[2] + side * tick
        gross = side * (px[3] / entry - 1) * 100
        rows.append({"i": l0, "day": d, "m": last[0], "side": side, "r_first": r1,
                     "exit_i": l1, "how": "close", "gross": gross,
                     "net": gross - 2 * COMM - tick / entry * 100})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# C. пробой диапазона открытия (Zarattini, Aziz 2023)
# --------------------------------------------------------------------------

def first_trade(g: R.Grid, d: int) -> int | None:
    """Индекс первой сделки дня: по какао торги начинаются в среднем в 08:59,
    а не в 07:00, поэтому "открытие" привязано к сделке, а не к часам."""
    t = np.nonzero(g.traded[d * g.nm:(d + 1) * g.nm])[0]
    return d * g.nm + t[0] if len(t) else None


def orb(g: R.Grid, days: np.ndarray, open_min: int | None = None, rng: int = 15,
        exit_min: int = 11 * 60 + 44, stop: bool = True) -> pd.DataFrame:
    """Диапазон первых rng минут сессии; вход по рынку на пробой, стоп - за
    противоположной границей, выход по времени. open_min=None - от первой
    сделки дня."""
    rows = []
    tick = g.spec.tick
    for d in days:
        b = d * g.nm
        if open_min is None:
            s0 = first_trade(g, d)
            if s0 is None or g.M[s0] + rng >= exit_min:
                continue
        else:
            s0 = b + open_min - DAY0
        s1 = s0 + rng
        hi, lo = np.nanmax(g.H[s0:s1]), np.nanmin(g.L[s0:s1])
        if not np.isfinite(hi) or not np.isfinite(lo) or hi <= lo:
            continue
        end = b + exit_min - DAY0
        H, L, O = g.H[s1:end], g.L[s1:end], g.O[s1:end]
        up = np.nonzero(H >= hi + tick)[0]
        dn = np.nonzero(L <= lo - tick)[0]
        ku = up[0] if len(up) else 10 ** 6
        kd = dn[0] if len(dn) else 10 ** 6
        if min(ku, kd) == 10 ** 6:
            continue
        side = 1 if ku < kd else -1
        k = min(ku, kd)
        entry = (hi + tick) if side > 0 else (lo - tick)
        stop_px = lo - tick if side > 0 else hi + tick
        seg_h, seg_l = H[k + 1:], L[k + 1:]
        hit = np.nonzero(seg_l <= stop_px if side > 0 else seg_h >= stop_px)[0]
        if stop and len(hit):
            exit_px, how, ei = stop_px - side * tick, "stop", s1 + k + 1 + hit[0]
        else:
            exit_px, how, ei = g.O[end], "time", end
        gross = side * (exit_px / entry - 1) * 100
        rows.append({"i": s1 + k, "day": d, "m": g.M[s1 + k], "side": side, "exit_i": ei,
                     "how": how, "gross": gross,
                     "net": gross - 2 * COMM - 2 * tick / entry * 100})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# D. отклонение от справедливой цены (ICE x курс)
# --------------------------------------------------------------------------

def fair_dev(g: R.Grid, si: np.ndarray, win: int = 120) -> np.ndarray:
    """Базис в % минус его скользящее среднее за win минут - "перекос"."""
    ice = g.ice()
    b = (np.log(g.C) - np.log(ice / 1000 * si / 1000)) * 100
    s = pd.Series(b)
    norm = s.rolling(win, min_periods=win // 2).mean().to_numpy()
    same = np.concatenate([g.D[win:] == g.D[:-win], np.zeros(win, bool)])
    dev = b - norm
    dev[~np.roll(same, win)] = np.nan
    return dev


def basis_trade(g: R.Grid, si: np.ndarray, days: np.ndarray, thr: float = 0.3,
                win: int = 120, hold: int = 60, m0: int = 705, m1: int = 1230,
                target: float = 1.0) -> pd.DataFrame:
    dev = fair_dev(g, si, win)
    tick = g.spec.tick
    i = np.nonzero((g.M >= m0) & (g.M < m1 - hold - 1) & np.isin(g.D, days) & g.traded
                   & np.isfinite(dev) & (np.abs(dev) >= thr))[0]
    side = -np.sign(dev[i]).astype(int)                 # перекос вверх - продаём
    entry = g.O[i + 1] + side * tick
    t_exit = np.minimum(i + 1 + hold, g.D[i] * g.nm + (R.LAST_EXIT - DAY0))
    exit_px = g.O[t_exit].copy()
    how = np.full(len(i), "time", dtype=object)
    tgt = entry * (1 + side * np.abs(dev[i]) * target / 100)
    H = np.array([np.max(g.H[a + 1:b + 1]) if b > a else np.nan for a, b in zip(i, t_exit)])
    L = np.array([np.min(g.L[a + 1:b + 1]) if b > a else np.nan for a, b in zip(i, t_exit)])
    hit = np.where(side > 0, H >= tgt, L <= tgt)
    exit_px = np.where(hit, tgt, exit_px)
    how = np.where(hit, "target", "time")
    gross = side * (exit_px / entry - 1) * 100
    cost = 2 * COMM + tick / entry * 100
    return pd.DataFrame({"i": i, "day": g.D[i], "m": g.M[i], "side": side, "dev": dev[i],
                         "exit_i": t_exit, "how": how, "gross": gross, "net": gross - cost})


def si_series(g: R.Grid) -> np.ndarray:
    """Курс (фьючерс Si) на сетке минут, из кэша data/cache/si_m1_full.parquet."""
    x = pd.read_parquet(ROOT / "data" / "cache" / "si_m1_full.parquet")
    t = x["begin"] + pd.Timedelta(minutes=1)
    d = pd.Index(g.days).get_indexer(t.dt.normalize())
    m = t.dt.hour * 60 + t.dt.minute
    ok = (d >= 0) & (m >= DAY0) & (m < R.DAY1)
    arr = np.full(len(g.C), np.nan)
    arr[d[ok] * g.nm + (m[ok].to_numpy() - DAY0)] = x["close"].to_numpy()[ok]
    return pd.Series(arr).ffill(limit=30).to_numpy()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "lead"
    asset = sys.argv[2] if len(sys.argv) > 2 else "COCOA"
    g = R.Grid(asset)
    per = periods(g)
    pd.set_option("display.width", 250)
    rows = []
    if cmd == "lead":
        for k in (5, 10, 20, 30):
            for gap in (0.2, 0.3, 0.5, 0.8):
                for hold in (15, 30, 60):
                    tr = lead_lag(g, per["TRAIN"], k, gap, hold)
                    sq = sequential(tr)
                    rows.append(stats(sq, dict(k=k, gap=gap, hold=hold)))
    elif cmd == "momentum":
        for first in ((-30, 0), (-60, 0), (11 * 60 + 45, 12 * 60 + 15)):
            for last in ((23 * 60 + 14, 23 * 60 + 44), (20 * 60, 20 * 60 + 29), (22 * 60 + 44, 23 * 60 + 44)):
                for thr in (0.0, 0.3, 0.6):
                    tr = intraday_momentum(g, per["TRAIN"], first, last, thr)
                    rows.append(stats(tr, dict(первое=(f"от 1-й сделки {-first[0]} мин" if first[0] < 0
                                                        else f"{first[0]//60}:{first[0]%60:02d}-{first[1]//60}:{first[1]%60:02d}"),
                                               последнее=f"{last[0]//60}:{last[0]%60:02d}", порог=thr)))
    elif cmd == "orb":
        for om, nm in ((None, "1-я сделка"), (11 * 60 + 45, "11:45")):
            for rng in (5, 15, 30, 60):
                for ex in (11 * 60 + 44, 20 * 60 + 29, 23 * 60 + 44):
                    if om is not None and ex <= om + rng:
                        continue
                    for st in (True, False):
                        tr = orb(g, per["TRAIN"], om, rng, ex, st)
                        rows.append(stats(tr, dict(открытие=nm, диапазон=rng,
                                                   выход=f"{ex//60}:{ex%60:02d}", стоп=st)))
    elif cmd == "basis":
        si = si_series(g)
        for win in (60, 120, 240):
            for thr in (0.2, 0.3, 0.5):
                for hold in (30, 60, 120):
                    tr = basis_trade(g, si, per["TRAIN"], thr, win, hold)
                    rows.append(stats(sequential(tr), dict(окно=win, порог=thr, удержание=hold)))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
