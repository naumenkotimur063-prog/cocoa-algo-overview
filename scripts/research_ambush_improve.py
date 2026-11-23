"""Поиск прибыльной ЗАСАДЫ (18.09.2026).

Задача пользователя: довести ЗАСАДУ до плюса на сделку после издержек.

ЗАЩИТА ОТ ПОДГОНКИ - главное в этом файле. Перебор сотен вариантов почти
гарантированно найдёт "прибыльный" по случайности. Поэтому:
  * TRAIN - дни до 2026-01-01. Все решения (окно, отступ, выходы, фильтры)
    принимаются только по нему.
  * TEST  - 2026-01-01 .. 2026-09-17. Открывается один раз, для финалистов,
    выбранных заранее по TRAIN. Подбор по TEST запрещён.
  * Учитывается число перепробованных вариантов.

Симуляция - на минутной сетке 07:00..23:49 (минуты без сделок заполнены
последней ценой, в них ничего не исполняется). Слот ставит ЗАЯВКИ ПО ОБЕ
СТОРОНЫ от последней цены ("стрэддл"): исполнившаяся первой живёт, вторая
снимается. Налив лимитки - проход уровня на DEPTH тиков. Выходы:
  hold - по рынку через N минут (или в 23:44, что раньше);
  tp   - пассивный лимит на цели (налив тоже по проходу на DEPTH тиков);
  sl   - стоп, исполнение на тик хуже уровня, проверяется с минуты налива.
Если в одну минуту сработали и стоп, и цель - считаем стоп.
Режим break - наоборот, стоп-заявки на пробой (вход по рынку, на тик хуже).

Издержки: 0.042% номинала за сторону (замер по счёту) + полтика за каждый
выход/вход по рынку. Скидки мейкеру нет (не подтверждена).

    python scripts/research_ambush_improve.py scan      перебор на TRAIN

ИТОГИ 18.09.2026 (% на сделку после издержек, все циклы; TEST открыт по
разу на каждого заранее выбранного финалиста):

  ВЕЧЕР ПОСЛЕ ЗАКРЫТИЯ ICE - ПОДТВЕРЖДЕНО. Слоты каждые 5 мин от закрытия
  ICE до 23:30, заявки с обеих сторон на 1.0% от последней цены, ожидание
  60 мин, выход на цене постановки (пассивно) или по рынку в 23:44, без стопа.
      какао   TRAIN +0.255% (t 3.8)   TEST +0.146% (t 1.5)
      кофе    TRAIN +0.290% (t 3.1)   TEST +0.604% (t 2.9)
  Один контракт за весь период: какао 67 сделок +0.315%, кофе 33 +0.391%,
  2.4 и 1.6 сделки в месяц. Выживает при наливе через 10 тиков, в обе
  стороны, в каждом году; объём в минуту налива - медиана 200 контрактов.
  Отступы 0.8 и 1.5 (справочно) на TEST тоже в плюсе.

  Не подтвердилось или отвергнуто на TRAIN:
    утро против хода дня (TRAIN +0.171% t 1.9 -> TEST -0.023%);
    день с отменой заявки при движении ICE в ту же сторону (механизм есть:
      валовая TEST +0.082%, но после издержек -0.010%);
    опора на цену закрытия ICE, пробой вместо отката, стопы, фильтры
    волатильности/объёма днём.
  Перебор: 1620 вариантов x 2 инструмента + ~250 на этапах 2-6.
"""

from __future__ import annotations

import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import strategy  # noqa: E402
from src.specs import OBSERVED_SIDE_PCT, SPECS  # noqa: E402

DAY0, DAY1 = 7 * 60, 23 * 60 + 50          # сетка минут
LAST_EXIT = 23 * 60 + 44
SPLIT = pd.Timestamp("2026-01-01")
COMM = OBSERVED_SIDE_PCT * 100             # % за сторону
OUT = ROOT / "data" / "backtest_all"


# --------------------------------------------------------------------------
# данные на минутной сетке
# --------------------------------------------------------------------------

class Grid:
    def __init__(self, asset: str):
        self.asset, self.spec = asset, SPECS[asset]
        b = pd.read_parquet(ROOT / "data" / "cache" / f"{asset}_m1_front_ext.parquet")
        b["d"] = b["begin"].dt.normalize()
        b["m"] = b["begin"].dt.hour * 60 + b["begin"].dt.minute
        b = b[(b["m"] >= DAY0) & (b["m"] < DAY1)]
        days = sorted(b["d"].unique())
        nm = DAY1 - DAY0
        self.days = pd.DatetimeIndex(days)
        n = len(days) * nm
        idx = pd.Index(days).get_indexer(b["d"]) * nm + (b["m"].to_numpy() - DAY0)
        O, H, L, C, V = (np.full(n, np.nan) for _ in range(5))
        for arr, col in ((O, "open"), (H, "high"), (L, "low"), (C, "close"), (V, "volume")):
            arr[idx] = b[col].to_numpy()
        traded = ~np.isnan(C)
        # заполнение пустых минут последней ценой ВНУТРИ дня
        c = pd.Series(C).groupby(np.repeat(np.arange(len(days)), nm)).ffill().to_numpy()
        self.C = c
        self.O = np.where(traded, O, c)
        self.H = np.where(traded, H, c)
        self.L = np.where(traded, L, c)
        self.V = np.nan_to_num(V)
        self.traded = traded
        self.nm = nm
        self.M = np.tile(np.arange(DAY0, DAY1), len(days))
        self.D = np.repeat(np.arange(len(days)), nm)
        # запас в конце, чтобы окна последнего дня не выходили за массив
        pad = 1000
        for a in ("C", "O", "H", "L", "V"):
            setattr(self, a, np.concatenate([getattr(self, a), np.full(pad, np.nan)]))
        self.traded = np.concatenate([traded, np.zeros(pad, bool)])
        self.M = np.concatenate([self.M, np.full(pad, -1)])
        self.D = np.concatenate([self.D, np.full(pad, -1)])
        self.ice_close = np.array([strategy.ice_close_minute(d.date()) for d in days])
        self._ice = None
        self.day_open = pd.Series(np.where(self.M >= 7 * 60, self.C, np.nan)).groupby(self.D).transform(
            lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan).to_numpy()


def _ice(self) -> np.ndarray:
    """Закрытие ICE на сетке минут. Минутный бар ICE с началом t известен в
    t+1, поэтому значение ставится на минуту t+1 и тянется вперёд не дольше
    10 минут (дольше - ICE не торгуется, NaN)."""
    if self._ice is None:
        x = pd.read_parquet(ROOT / "data" / "cache" / "ice_cc_m1_full.parquet")
        t = x["begin"] + pd.Timedelta(minutes=1)
        d = pd.Index(self.days).get_indexer(t.dt.normalize())
        m = t.dt.hour * 60 + t.dt.minute
        ok = (d >= 0) & (m >= DAY0) & (m < DAY1)
        arr = np.full(len(self.C), np.nan)
        arr[d[ok] * self.nm + (m[ok].to_numpy() - DAY0)] = x["close"].to_numpy()[ok]
        self._ice = pd.Series(arr).ffill(limit=10).to_numpy()
    return self._ice


Grid.ice = _ice


def features(g: Grid, i: np.ndarray) -> pd.DataFrame:
    """Признаки слота - только по прошлому (минуты до слота)."""
    C = g.C
    ref = C[i - 1]
    f = pd.DataFrame({"i": i, "day": g.D[i], "m": g.M[i]})
    ok60 = g.D[i - 61] == g.D[i]
    f["mv60"] = np.where(ok60, np.abs(ref / C[i - 61] - 1) * 100, np.nan)
    f["ret60"] = np.where(ok60, (ref / C[i - 61] - 1) * 100, np.nan)
    f["ret15"] = np.where(g.D[i - 16] == g.D[i], (ref / C[i - 16] - 1) * 100, np.nan)
    f["dayret"] = (ref / g.day_open[i] - 1) * 100
    r = np.diff(np.log(C), prepend=np.nan)
    win = swv(r, 60)                                   # win[k] = r[k..k+59]
    f["rv60"] = np.where(ok60, np.nanstd(win[i - 60], axis=1) * 100, np.nan)
    vw = swv(g.V, 30)
    f["vol30"] = vw[i - 30].sum(1)
    f["ice_open"] = (g.M[i] >= 11 * 60 + 45) & (g.M[i] < g.ice_close[g.D[i]])
    return f


# --------------------------------------------------------------------------
# симуляция
# --------------------------------------------------------------------------

def simulate(g: Grid, cfg: dict, slots: np.ndarray) -> pd.DataFrame:
    """Все слоты независимо (внахлёст). Возвращает сделки. Считаем порциями,
    чтобы окна удержания до 10 часов не съели память."""
    parts = [_simulate(g, cfg, slots[k:k + 3000]) for k in range(0, len(slots), 3000)]
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["i", "day", "m", "side", "fill", "exit_i", "how", "gross", "net"])


def _simulate(g: Grid, cfg: dict, slots: np.ndarray) -> pd.DataFrame:
    tick, dep = g.spec.tick, cfg.get("depth", 2)
    off, wait, hold = cfg["off"] / 100, cfg["wait"], cfg["hold"]
    if cfg.get("off_arr") is not None:          # плавающий отступ: свой на каждый слот
        off = cfg["off_arr"][slots] / 100
    tp, sl, mode = cfg.get("tp"), cfg.get("sl"), cfg.get("mode", "fade")
    i = slots
    ref = g.C[i - 1]
    if cfg.get("anchor") == "ice_close":
        # опора - цена Мосбиржи на закрытии ICE: после него новой информации о
        # справедливой цене почти нет, уход от неё - шум
        d = g.D[i]
        ref = g.C[d * g.nm + (g.ice_close[d] - DAY0) - 1]
    up = np.ceil(ref * (1 + off) / tick - 1e-9) * tick
    dn = np.floor(ref * (1 - off) / tick + 1e-9) * tick
    Hw, Lw = swv(g.H, wait)[i], swv(g.L, wait)[i]
    same_day = swv(g.D, wait)[i] == g.D[i][:, None]
    if mode == "fade":
        hit_up = (Hw >= up[:, None] + dep * tick) & same_day      # продали на up
        hit_dn = (Lw <= dn[:, None] - dep * tick) & same_day      # купили на dn
    else:
        hit_up = (Hw >= up[:, None]) & same_day                   # пробой вверх - покупка
        hit_dn = (Lw <= dn[:, None]) & same_day
    if cfg.get("dev_arr") is not None:
        # сторону выбирает отклонение от справедливой цены ICE x курс:
        # базис выше нормы - ставим только продажу, ниже - только покупку
        dv = cfg["dev_arr"][i]
        thr = cfg.get("dev_thr", 0.3)
        hit_up &= (dv >= thr)[:, None]
        hit_dn &= (dv <= -thr)[:, None]
    if cfg.get("side_rule") == "against_day":
        # только одна заявка - против движения с 07:00 (логика РАССВЕТА):
        # день вверх - ставим лишь продажу сверху, вниз - лишь покупку снизу
        dr = ref / g.day_open[i] - 1
        hit_up &= (dr > 0)[:, None]
        hit_dn &= (dr < 0)[:, None]
    fu = np.where(hit_up.any(1), hit_up.argmax(1), 10 ** 6)
    fd = np.where(hit_dn.any(1), hit_dn.argmax(1), 10 ** 6)
    filled = (fu < 10 ** 6) | (fd < 10 ** 6)
    filled &= fu != fd                                             # оба в одну минуту - неясно, пропуск
    k = np.minimum(fu, fd)[filled]
    i, ref, up, dn = i[filled], ref[filled], up[filled], dn[filled]
    is_up = (fu < fd)[filled]
    if mode == "fade":
        side = np.where(is_up, -1, 1)
        entry = np.where(is_up, up, dn)
        in_cost = 0.0
    else:
        side = np.where(is_up, 1, -1)
        entry = np.where(is_up, up, dn) + side * tick               # стоп исполняется на тик хуже
        in_cost = 0.5
    f = i + k                                                       # минута налива
    if cfg.get("ice_filter") is not None:
        # заявка снимается ДО налива, если ICE к минуте f-1 ушла в ту же
        # сторону больше чем на ice_filter x отступ (знание - только прошлое)
        ice = g.ice()
        r_ice = (ice[f - 1] / ice[i - 1] - 1) * 100
        move = np.where(is_up, 1.0, -1.0)
        keep = ~np.isnan(r_ice) & (move * r_ice < cfg["ice_filter"] * cfg["off"])
        i, ref, up, dn, is_up, side, entry, f = (x[keep] for x in (i, ref, up, dn, is_up, side, entry, f))
    day_end = g.D[f] * g.nm + (LAST_EXIT - DAY0)
    t_exit = np.minimum(f + hold, day_end)
    H2, L2 = swv(g.H, hold + 1)[f], swv(g.L, hold + 1)[f]          # [f .. f+hold]
    span = np.arange(hold + 1)[None, :] <= (t_exit - f)[:, None]
    exit_px = g.O[t_exit].copy()
    how = np.full(len(f), "time", dtype=object)
    out_cost = np.full(len(f), 0.5)
    first_sl = np.full(len(f), 10 ** 6)
    first_tp = np.full(len(f), 10 ** 6)
    if sl:
        stop = entry * (1 - side * sl / 100)
        stop = np.where(side > 0, np.floor(stop / tick) * tick, np.ceil(stop / tick) * tick)
        hit = np.where(side[:, None] > 0, L2 <= stop[:, None], H2 >= stop[:, None]) & span
        first_sl = np.where(hit.any(1), hit.argmax(1), 10 ** 6)
    if tp is not None:
        # tp - доля пути от входа обратно к ref (1.0 = цель ровно ref) либо "pct"
        dist = np.abs(entry - ref) * tp if cfg.get("tp_mode", "frac") == "frac" else entry * tp / 100
        tgt = entry + side * dist
        tgt = np.where(side > 0, np.ceil(tgt / tick) * tick, np.floor(tgt / tick) * tick)
        hit = np.where(side[:, None] > 0, H2 >= tgt[:, None] + dep * tick,
                       L2 <= tgt[:, None] - dep * tick) & span
        hit[:, 0] = False                                           # в минуту налива цель не берём
        first_tp = np.where(hit.any(1), hit.argmax(1), 10 ** 6)
    use_sl = (first_sl < 10 ** 6) & (first_sl <= first_tp)
    use_tp = (first_tp < 10 ** 6) & ~use_sl
    if sl:
        exit_px = np.where(use_sl, stop - side * tick, exit_px)
        how[use_sl] = "sl"
    if tp is not None:
        exit_px = np.where(use_tp, tgt, exit_px)
        how[use_tp] = "tp"
        out_cost = np.where(use_tp, 0.0, out_cost)
    exit_min = np.where(use_sl, f + first_sl, np.where(use_tp, f + first_tp, t_exit))
    tick_pct = tick / entry * 100
    gross = side * (exit_px / entry - 1) * 100
    net = gross - 2 * COMM - (in_cost + out_cost) * tick_pct
    return pd.DataFrame({"i": i, "day": g.D[i], "m": g.M[i], "side": side, "fill": f,
                         "exit_i": exit_min, "how": how, "gross": gross, "net": net})


def one_contract(tr: pd.DataFrame, slots: np.ndarray, wait: int) -> pd.DataFrame:
    """Один контракт: следующий слот - только после выхода или конца ожидания."""
    fill_of = dict(zip(tr["i"], zip(tr["exit_i"], tr.index)))
    keep, busy = [], -1
    for s in slots:
        if s < busy:
            continue
        if s in fill_of:
            e, ix = fill_of[s]
            keep.append(ix)
            busy = e + 1
        else:
            busy = s + wait
    return tr.loc[keep]


def slots_for(g: Grid, m0: int, m1: int, step: int, days: np.ndarray) -> np.ndarray:
    ok = (g.M >= m0) & (g.M < m1) & ((g.M - m0) % step == 0) & np.isin(g.D, days)
    ok &= g.M >= DAY0 + 61                                          # есть час истории
    return np.nonzero(ok)[0]


def summarize(tr: pd.DataFrame, ndays: int) -> dict:
    if len(tr) < 30:
        return {"n": len(tr)}
    per_day = tr.groupby("day")["net"].sum()             # t по дневным суммам:
    t_day = per_day.mean() / (per_day.std(ddof=1) / np.sqrt(len(per_day))) if len(per_day) > 2 else np.nan
    return {"n": len(tr), "days": tr["day"].nunique(), "gross": tr["gross"].mean(),
            "net": tr["net"].mean(), "t_day": t_day, "win": (tr["net"] > 0).mean() * 100,
            "tp%": (tr["how"] == "tp").mean() * 100, "sl%": (tr["how"] == "sl").mean() * 100}


WINDOWS = {"утро 07:01-11:45": (7 * 60 + 1, 11 * 60 + 45), "ICE 11:45-20:30": (11 * 60 + 45, 20 * 60 + 30),
           "вечер 20:30-23:30": (20 * 60 + 30, 23 * 60 + 30)}


def scan(asset: str = "COCOA") -> pd.DataFrame:
    g = Grid(asset)
    train = np.nonzero(g.days < SPLIT)[0]
    rows = []
    grid = list(product(WINDOWS.items(), ("fade", "break"), (0.2, 0.3, 0.4, 0.6, 0.8, 1.0),
                        (15, 30, 60, 120, 600), (None, 0.5, 1.0), (None, 0.5, 1.0)))
    print(f"{asset}: TRAIN {g.days[train[0]].date()}..{g.days[train[-1]].date()} ({len(train)} дней), "
          f"вариантов {len(grid)}", flush=True)
    for (wname, (m0, m1)), mode, off, hold, tp, sl in grid:
        if mode == "break" and tp is not None and tp > 0.9:
            continue
        cfg = dict(off=off, wait=60, hold=hold, tp=tp, sl=sl, mode=mode, depth=2)
        sl_ = slots_for(g, m0, m1, 5, train)
        tr = simulate(g, cfg, sl_)
        s = summarize(tr, len(train))
        rows.append({"asset": asset, "window": wname, **cfg, **s})
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"improve_scan_{asset}.csv", index=False)
    return res


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "scan"
    if cmd == "scan":
        for a in sys.argv[2:] or ["COCOA"]:
            r = scan(a)
            pd.set_option("display.width", 250)
            r = r[r["n"] >= 300]
            print(r.sort_values("net", ascending=False).head(25).round(3).to_string(index=False))
            print("\nпо окнам и режимам, лучший вариант:")
            print(r.loc[r.groupby(["window", "mode"])["net"].idxmax()].round(3).to_string(index=False))
