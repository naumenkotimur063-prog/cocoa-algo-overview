"""Единый бэктест ВСЕХ моделей по одним правилам (18.09.2026).

Зачем. Исследования РАССВЕТА и ЗАСАДЫ писались в разное время разными
скриптами. 18.09 выяснилось, что плюс ЗАСАДЫ был артефактом: функция fills()
в ambush_postmortem.py выбирала из перекрывающихся заявок ту, что налилась,
зная следующие 60 минут. Здесь всё пересчитано заново одним кодом.

Правила - те же, что у боевых контуров:

РАССВЕТ  z по strategy.daily_drift (07:00 -> бар до минуты сигнала), норма по
         60 прошлым дням (минимум 20), порог 0.75. Вход по закрытию бара перед
         сигналом (живые замеры: проскальзывание к нему -0.005%). Выход:
         close - последний бар до 23:45; ice - последний бар до закрытия ICE;
         converge - первая минута с 11:45, когда side*(базис-норма) >= 0,
         иначе закрытие ICE. Издержки - замеренные, по рынку на обоих концах.

ЗАСАДА   цикл каждые 5 минут 11:45..18:25, лимитка на 0.4% от последней цены,
         ожидание 60 мин, налив = проход уровня на 2 тика (калибровка cross),
         выход по open бара через 60 мин после налива. Вход пассивный, выход
         по рынку (полспреда). Сторона - по номеру цикла, как pick_side.
         Два счёта:
           все циклы     - как теневой журнал, циклы внахлёст; среднее на
                           сделку честное, сумма за день - НЕ доходность;
           один контракт - следующая заявка только после выхода или конца
                           окна ожидания; решение только по прошлому. Это
                           доходность, которую дал бы реальный счёт.

Ограничения. Фронтальный контракт в кэше выбран по объёму ТОГО ЖЕ дня
(в боевом коде - по прошлым дням): расходится только в дни смены контракта,
несколько дней в квартал. Варианты РАССВЕТА (порог 0.75, 10:30, выход ICE,
гибрид) подобраны на этих же данных - это не проверка вне выборки. Вне
выборки только форвард-тест с 08.09.

    python scripts/backtest_all.py        пишет data/backtest_all/*.csv
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import strategy  # noqa: E402
from src.specs import SPECS  # noqa: E402


def _load(name: str, path: Path):
    argv, sys.argv = sys.argv, [sys.argv[0]]       # ambush_live читает флаги при импорте
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    sys.argv = argv
    return m


al = _load("ambush_live", ROOT / "scripts" / "ambush_live.py")
cv = _load("research_dawn_converge", ROOT / "scripts" / "research_dawn_converge.py")

OUT = ROOT / "data" / "backtest_all"
THR = strategy.ENTRY_Z
EXIT_MIN = 23 * 60 + 45
FORWARD_FROM = date(2026, 9, 8)

OPEN_FIRST, OPEN_LAST, STEP, WAIT, HOLD, DEPTH = 11 * 60 + 45, 18 * 60 + 25, 5, 60, 60, 2

DAWN = [  # имя, инструмент, z, минута сигнала, выход
    ("РАССВЕТ", "COCOA", "z_m660", 660, "close"),
    ("РАССВЕТ", "COFFEE", "z_m660", 660, "close"),
    ("С ВЕЧЕРА", "COCOA", "z_e660", 660, "close"),
    ("С ВЕЧЕРА", "COFFEE", "z_e660", 660, "close"),
    ("РАНО", "COCOA", "z_m630", 630, "close"),
    ("ДО ICE", "COCOA", "z_m660", 660, "ice"),
    ("РАНО ДО ICE", "COCOA", "z_m630", 630, "ice"),
    ("ДО СХОЖДЕНИЯ", "COCOA", "z_m660", 660, "converge"),
    ("ГИБРИД", "COFFEE", "z_h", 660, "close"),
]
AMBUSH = ["ЗАСАДА", "НА РАССВЕТЕ", "ПО ШКАЛЕ", "ПО ШКАЛЕ 11:45", "С ФИЛЬТРОМ"]


# --------------------------------------------------------------------------
# данные
# --------------------------------------------------------------------------

def load_bars(asset: str) -> pd.DataFrame:
    b = pd.read_parquet(ROOT / "data" / "cache" / f"{asset}_m1_front.parquet")
    last = b["begin"].max().date()
    try:
        fresh = strategy.front_contract_bars(asset, days=(date.today() - last).days + 3)
        fresh = fresh[(fresh["begin"].dt.date > last) & (fresh["begin"].dt.date < date.today())]
        b = pd.concat([b, fresh], ignore_index=True)
    except Exception as e:                           # noqa: BLE001
        print(f"{asset}: свежие дни не загружены ({type(e).__name__}), считаю по кэшу")
    b = b.drop_duplicates("begin").sort_values("begin").reset_index(drop=True)
    b["date"] = b["begin"].dt.normalize()
    return b


def zscore(drift: pd.Series) -> pd.Series:
    """Как strategy.compute: норма только по прошлым дням, пропуски выброшены."""
    s = drift.dropna()
    past = s.shift(1)
    z = (s - past.rolling(strategy.LOOKBACK, strategy.MIN_HISTORY).mean()) \
        / past.rolling(strategy.LOOKBACK, strategy.MIN_HISTORY).std()
    return z.reindex(drift.index)


def day_table(bars: pd.DataFrame) -> pd.DataFrame:
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    t = pd.DataFrame(index=sorted(bars["date"].unique()))
    for cut in (660, 630, 705):
        dd = strategy.daily_drift(bars, cut_min=cut).set_index("date")
        t[f"z_m{cut}"] = zscore(dd["drift_pct"])
        t[f"p_{cut}"] = dd["p_11"]
    ev = strategy.daily_drift(bars, mode="evening").set_index("date")
    t["z_e660"] = zscore(ev["drift_pct"])
    t["z_h"] = (t["z_m660"] + t["z_e660"]) / 2
    t["p_close"] = bars[mins < EXIT_MIN].groupby("date")["close"].last()
    cm = bars["date"].dt.date.map({d: strategy.ice_close_minute(d)
                                   for d in bars["date"].dt.date.unique()})
    t["p_ice"] = bars[mins < cm].groupby("date")["close"].last()
    t.index = pd.Index([d.date() for d in t.index])
    return t


def converge_exits(bars: pd.DataFrame, t: pd.DataFrame) -> pd.Series:
    """Цена выхода ДО СХОЖДЕНИЯ по дням, где есть ICE и курс (NaN - нет данных)."""
    _, ice, si = cv.load()
    m = cv.basis_series(bars, ice, si)
    m["min"] = m["begin"].dt.hour * 60 + m["begin"].dt.minute
    ice_days = set(ice["ts"].dt.date)
    out, prev_ref = {}, None
    for d, g in m.groupby("d"):
        cm = strategy.ice_close_minute(d)
        valid = g[g["basis"].notna() & (g["min"] < cm)]
        ref = prev_ref
        if not valid.empty:
            prev_ref = float(valid["basis"].iloc[-1])
        if ref is None or d not in ice_days or d not in t.index:
            continue
        z = t.at[d, "z_m660"]
        if pd.isna(z) or abs(z) <= THR:
            out[d] = np.nan if pd.isna(z) else t.at[d, "p_ice"]
            continue
        side = -1 if z > 0 else 1
        after = valid[valid["min"] >= 11 * 60 + 45]
        hit = after[side * (after["basis"] - ref) >= 0]
        out[d] = float(hit["close"].iloc[0]) if not hit.empty else t.at[d, "p_ice"]
    return pd.Series(out)


# --------------------------------------------------------------------------
# РАССВЕТ
# --------------------------------------------------------------------------

def dawn_trades(asset: str, t: pd.DataFrame, zcol: str, cut: int, exit_: str,
                conv: pd.Series | None) -> pd.DataFrame:
    spec = SPECS[asset]
    rows = []
    for d, r in t.iterrows():
        z = r[zcol]
        if pd.isna(z):
            continue
        if exit_ == "converge":
            if conv is None or d not in conv.index or pd.isna(conv[d]):
                continue
            px_exit = conv[d]
        else:
            px_exit = r["p_close" if exit_ == "close" else "p_ice"]
        side = -1 if z > THR else (1 if z < -THR else 0)
        entry = r[f"p_{cut}"]
        ret = 0.0
        if side:
            if pd.isna(entry) or pd.isna(px_exit):
                continue
            ret = side * (px_exit / entry - 1) * 100 - spec.cost_pct(entry)
        rows.append({"d": d, "z": z, "side": side, "ret": ret})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# ЗАСАДА
# --------------------------------------------------------------------------

def ambush_slots(bars: pd.DataFrame) -> pd.DataFrame:
    """Все слоты всех дней с исходом для обеих сторон."""
    spec = SPECS["COCOA"]
    rows = []
    for d, day in bars.groupby(bars["date"].dt.date):
        mins = (day["begin"].dt.hour * 60 + day["begin"].dt.minute).to_numpy()
        hi, lo, op, cl = (day[c].to_numpy() for c in ("high", "low", "open", "close"))
        for mnt in range(OPEN_FIRST, OPEN_LAST + 1, STEP):
            k = np.searchsorted(mins, mnt)
            if k == 0 or k >= len(mins):
                continue
            ref = float(cl[k - 1])
            w_end = np.searchsorted(mins, mnt + WAIT)
            if w_end <= k:
                continue
            a = np.searchsorted(mins, mnt - 60) - 1     # последний бар раньше часа назад
            move60 = abs(ref / cl[a] - 1) * 100 if a >= 0 and mins[a] < mnt - 60 else np.nan
            r = {"d": d, "slot": mnt, "move60": move60}
            for side, tag in ((1, "L"), (-1, "S")):
                limit = al.round_away(ref * (1 - side * al.OFFSET_PCT / 100), side, spec.tick)
                pen = ((hi[k:w_end] - limit) if side < 0 else (limit - lo[k:w_end])) / spec.tick
                hit = np.nonzero(pen >= DEPTH - 1e-9)[0]
                r[f"{tag}_fill"], r[f"{tag}_gross"], r[f"{tag}_net"], r[f"{tag}_exit"] = \
                    False, np.nan, np.nan, np.nan
                if hit.size:
                    ft = mins[k + hit[0]]
                    e = np.searchsorted(mins, ft + HOLD)
                    if e >= len(mins):
                        r[f"{tag}_fill"] = None             # выход за пределами дня
                        continue
                    g = side * (op[e] / limit - 1) * 100
                    r[f"{tag}_fill"], r[f"{tag}_gross"] = True, g
                    r[f"{tag}_net"] = g - spec.cost_pct(limit, True, False)
                    r[f"{tag}_exit"] = mins[e]
            rows.append(r)
    return pd.DataFrame(rows)


def side_rule(name: str, seq: int, z0: float, z1: float) -> int:
    alt = -1 if seq % 2 == 0 else 1
    if name == "НА РАССВЕТЕ":
        if pd.isna(z0) or abs(z0) <= al.Z_THRESHOLD:
            return alt
        fav = 1 if z0 < 0 else -1
        return fav if seq % al.Z_RATIO != al.Z_RATIO - 1 else -fav
    if name in ("ПО ШКАЛЕ", "ПО ШКАЛЕ 11:45"):
        z = z0 if name == "ПО ШКАЛЕ" else z1
        r = 1 if pd.isna(z) else al.scale_ratio(z)
        if r == 1:
            return alt
        fav = 1 if z < 0 else -1
        return fav if seq % (r + 1) != r else -fav
    return alt


def ambush_run(name: str, S: pd.DataFrame, t: pd.DataFrame, one: bool) -> pd.DataFrame:
    """Сделки варианта. one=True - один контракт, без перекрытия."""
    out = []
    for d, g in S.groupby("d"):
        z0 = t.at[d, "z_m660"] if d in t.index else np.nan
        z1 = t.at[d, "z_m705"] if d in t.index else np.nan
        seq, busy = 0, -1
        for r in g.itertuples(index=False):
            if one and r.slot < busy:
                continue
            if name == "С ФИЛЬТРОМ" and not (r.move60 >= al.MOVE_MIN_PCT):
                continue
            side = side_rule(name, seq, z0, z1)
            seq += 1
            tag = "L" if side > 0 else "S"
            fill = getattr(r, f"{tag}_fill")
            if fill is None:                     # выход не помещается в день
                busy = 10 ** 6
                continue
            if fill:
                out.append({"d": d, "slot": r.slot, "side": side,
                            "gross": getattr(r, f"{tag}_gross"), "net": getattr(r, f"{tag}_net")})
                busy = getattr(r, f"{tag}_exit")
            else:
                busy = r.slot + WAIT
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# статистика
# --------------------------------------------------------------------------

def tstat(x) -> float:
    x = np.asarray(x, float)
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def stats(daily: pd.Series, trades: pd.Series, n_days: int) -> dict:
    """daily - сумма % за каждый торговый день (с нулями), trades - % по сделкам."""
    cum = daily.cumsum()
    k = len(daily) // 2
    return {
        "дней": n_days, "сделок": len(trades),
        "итог_%": daily.sum(), "на_сделку_%": trades.mean() if len(trades) else np.nan,
        "t_сделок": tstat(trades), "t_дней": tstat(daily),
        "win_%": (trades > 0).mean() * 100 if len(trades) else np.nan,
        "sharpe": daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else np.nan,
        "просадка_%": (cum - cum.cummax()).min(),
        "1я_пол_%": daily.iloc[:k].sum(), "2я_пол_%": daily.iloc[k:].sum(),
        "с": str(daily.index.min()), "по": str(daily.index.max()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    bars = {a: load_bars(a) for a in ("COCOA", "COFFEE")}
    tabs = {a: day_table(b) for a, b in bars.items()}
    conv = converge_exits(bars["COCOA"], tabs["COCOA"])

    summary, daily_all = [], {}
    for name, asset, zcol, cut, ex in DAWN:
        tr = dawn_trades(asset, tabs[asset], zcol, cut, ex, conv if ex == "converge" else None)
        daily = tr.set_index("d")["ret"]
        key = f"РАССВЕТ {name} / {SPECS[asset].name}" if name != "РАССВЕТ" else f"РАССВЕТ / {SPECS[asset].name}"
        summary.append({"семейство": "РАССВЕТ", "модель": key,
                        **stats(daily, tr[tr["side"] != 0]["ret"], len(tr))})
        daily_all[key] = daily
        if ex == "converge":                      # ДО ICE на тех же днях - честное сравнение
            same = dawn_trades(asset, tabs[asset], zcol, cut, "ice", None)
            same = same[same["d"].isin(tr["d"])]
            summary.append({"семейство": "РАССВЕТ", "модель": "  для сравнения: ДО ICE на тех же днях",
                            **stats(same.set_index("d")["ret"], same[same["side"] != 0]["ret"], len(same))})

    S = ambush_slots(bars["COCOA"])
    S = S[S["d"].isin(set(tabs["COCOA"].dropna(subset=["z_m660", "z_m705"]).index))]
    S.to_parquet(OUT / "ambush_slots.parquet")
    days = sorted(S["d"].unique())
    for name in AMBUSH:
        for one, lbl in ((False, "все циклы"), (True, "один контракт")):
            tr = ambush_run(name, S, tabs["COCOA"], one)
            daily = tr.groupby("d")["net"].sum().reindex(days, fill_value=0.0)
            st = stats(daily, tr["net"], len(days))
            st["до_издержек_%"] = tr["gross"].mean()
            st["лонг_доля_%"] = (tr["side"] > 0).mean() * 100
            summary.append({"семейство": "ЗАСАДА", "модель": f"{name} ({lbl})", **st})
            if one:
                daily_all[f"ЗАСАДА {name}"] = daily

    sm = pd.DataFrame(summary)
    sm.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(daily_all).sort_index().to_csv(OUT / "daily.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(sm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
