"""ЗАСАДА ПО ШКАЛЕ с z на 11:45 вместо 11:00 (18.09.2026).

Идея пользователя. ЗАСАДА начинает работать в 11:45, а z для шкалы берётся
на 11:00. Сорок пять минут между ними выбрасываются, хотя за это время цена
успевает пройти заметную часть дневного хода (18.09 какао z=-0.71 в 11:00,
а к 11:45 уже шло падение). Если считать дрейф 07:00 -> 11:44, шкала видит
всё утро целиком.

Прямая симуляция, как у восстановителя (scripts/ambush_backfill.py):
цикл каждые 5 минут с 11:45 до 18:25, отступ 0.4%, ожидание 60 минут,
удержание 60 минут, налив - проход уровня на 2 тика (калибровка cross),
выход по open первого бара через 60 минут после налива. Сторона цикла - по
номеру цикла и шкале, ровно как в ambush_live.pick_side.

Сравниваются на ОДНИХ И ТЕХ ЖЕ днях и слотах:
  1:1        обычная ЗАСАДА, стороны чередуются
  ШКАЛА 11:00  z по дрейфу 07:00 -> 10:59 (как сейчас)
  ШКАЛА 11:45  z по дрейфу 07:00 -> 11:44, нормировка по той же мере за
               60 прошлых дней

Заглядывания вперёд нет: бар 11:44 закрыт в 11:44:59, первый цикл
открывается в 11:45 по цене закрытия того же бара.

    python scripts/research_ambush_scale1145.py
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import strategy  # noqa: E402
from src.specs import SPECS  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0]]          # ambush_live читает флаги при импорте
_s = importlib.util.spec_from_file_location("ambush_live", ROOT / "scripts" / "ambush_live.py")
al = importlib.util.module_from_spec(_s)
_s.loader.exec_module(al)
sys.argv = _argv

ASSET = "COCOA"
SPEC = SPECS[ASSET]
TICK = SPEC.tick
OPEN_FIRST, OPEN_LAST, STEP = 11 * 60 + 45, 18 * 60 + 25, 5
DEPTH = 2                     # cross = проход на 2 тика
CUTS = {"z11:00": 660, "z11:45": 705}


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def load_bars() -> pd.DataFrame:
    b = pd.read_parquet(ROOT / "data" / "cache" / f"{ASSET}_m1_front.parquet")
    last = b["begin"].max().date()
    try:                                              # дотянуть свежие дни из ISS
        fresh = strategy.front_contract_bars(ASSET, days=(date.today() - last).days + 3)
        fresh = fresh[(fresh["begin"].dt.date > last) & (fresh["begin"].dt.date < date.today())]
        b = pd.concat([b, fresh], ignore_index=True)
    except Exception as e:                           # noqa: BLE001
        print(f"свежие дни не загружены ({type(e).__name__}), считаю по кэшу")
    b = b.drop_duplicates("begin").sort_values("begin").reset_index(drop=True)
    b["date"] = b["begin"].dt.normalize()
    return b


def z_series(bars: pd.DataFrame, cut: int) -> pd.Series:
    """z как в strategy.compute: норма по 60 прошлым дням, минимум 20."""
    d = strategy.daily_drift(bars, cut_min=cut).set_index("date")["drift_pct"]
    past = d.shift(1)
    z = (d - past.rolling(strategy.LOOKBACK, strategy.MIN_HISTORY).mean()) \
        / past.rolling(strategy.LOOKBACK, strategy.MIN_HISTORY).std()
    z.index = z.index.date
    return z


def side_of(seq: int, z: float | None) -> int:
    """Копия ambush_live.pick_side для SCALE (z=None - чередование)."""
    r = al.scale_ratio(z)
    if r == 1:
        return -1 if seq % 2 == 0 else 1
    fav = 1 if z < 0 else -1
    return fav if seq % (r + 1) != r else -fav


def slots_of_day(day: pd.DataFrame) -> list[dict]:
    """Все слоты дня с исходом для ОБЕИХ сторон: сторону выберет вариант."""
    idx = day.index
    mins = idx.hour * 60 + idx.minute
    hi, lo, op, cl = (day[c].to_numpy() for c in ("high", "low", "open", "close"))
    out = []
    for seq, mnt in enumerate(range(OPEN_FIRST, OPEN_LAST + 1, STEP)):
        k = np.searchsorted(mins, mnt)                    # первый бар >= слота
        if k == 0 or k >= len(day):
            continue
        ref = float(cl[k - 1])
        w_end = np.searchsorted(mins, mnt + 60)
        if w_end <= k:
            continue
        res = {"seq": seq, "slot": mnt}
        for side in (-1, 1):
            limit = al.round_away(ref * (1 - side * al.OFFSET_PCT / 100), side, TICK)
            pen = ((hi[k:w_end] - limit) if side < 0 else (limit - lo[k:w_end])) / TICK
            hit = np.nonzero(pen >= DEPTH - 1e-9)[0]
            ret = None
            if hit.size:
                ft = mins[k + hit[0]]
                e = np.searchsorted(mins, ft + 60)
                if e < len(day):
                    ret = side * (op[e] / limit - 1) * 100 - SPEC.cost_pct(limit, True, True)
            res[side] = ret
        out.append(res)
    return out


def tstat(x: np.ndarray) -> float:
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan


if __name__ == "__main__":
    bars = load_bars()
    zs = {k: z_series(bars, c) for k, c in CUTS.items()}
    days = sorted(d for d in zs["z11:00"].dropna().index
                  if d in zs["z11:45"].dropna().index)

    # базовая таблица: день, слот, исход покупки и продажи
    rows = []
    for d in days:
        day = bars[bars["begin"].dt.date == d].set_index("begin").sort_index()
        for s in slots_of_day(day):
            rows.append({"d": d, **s})
    S = pd.DataFrame(rows)
    S["z11:00"] = S["d"].map(zs["z11:00"])
    S["z11:45"] = S["d"].map(zs["z11:45"])

    # безусловный дрейф наливов: средняя покупка минус средняя продажа / 2
    L, Sh = S[1].dropna(), S[-1].dropna()
    trend = (L.mean() - Sh.mean()) / 2

    def run(zcol: str | None) -> pd.DataFrame:
        side = [side_of(q, None if zcol is None else z)
                for q, z in zip(S["seq"], S[zcol] if zcol else [None] * len(S))]
        ret = [r1 if sd > 0 else r_1 for sd, r1, r_1 in zip(side, S[1], S[-1])]
        t = pd.DataFrame({"d": S["d"], "side": side, "ret": ret}).dropna(subset=["ret"])
        t["adj"] = t["ret"] - t["side"] * trend
        return t

    V = {"1:1": run(None), "ШКАЛА 11:00": run("z11:00"), "ШКАЛА 11:45": run("z11:45")}

    hr(f"{SPEC.name}: {days[0]} .. {days[-1]}, дней {len(days)}, слотов {len(S)}")
    print(f"налив = проход на {DEPTH} тика, издержки круга "
          f"{SPEC.cost_pct(float(bars['close'].iloc[-1]), True, True):.3f}%")
    print(f"безусловный перекос: покупка {L.mean():+.3f}%, продажа {Sh.mean():+.3f}% на сделку")
    print("'без тренда' - из каждой сделки убран этот перекос, иначе падение какао")
    print("за два года выдало бы любой крен в продажи за качество сигнала.\n")

    k = len(days) // 2
    first = set(days[:k])
    print(f"{'вариант':>12} {'сделок':>7} {'лонг/шорт':>10} {'на сделку':>10} {'t':>6} "
          f"{'без тренда':>11} {'t':>6} {'1-я пол.':>9} {'2-я пол.':>9} {'win':>5}")
    print("-" * 96)
    for nm, t in V.items():
        a = t["adj"].to_numpy()
        h1 = t[t["d"].isin(first)]["adj"].mean()
        h2 = t[~t["d"].isin(first)]["adj"].mean()
        nl = (t["side"] > 0).sum()
        print(f"{nm:>12} {len(t):>7} {f'{nl}/{len(t) - nl}':>10} {t['ret'].mean():>+9.3f}% "
              f"{tstat(t['ret'].to_numpy()):>+6.2f} {a.mean():>+10.3f}% {tstat(a):>+6.2f} "
              f"{h1:>+8.3f}% {h2:>+8.3f}% {(t['ret'] > 0).mean() * 100:>4.0f}%")

    # ------------------------------------------------------------------
    hr("ВЫИГРЫШ К 1:1 ПО ДНЯМ (без тренда, сумма % за день)")
    print("Единица наблюдения - день: внутри дня сделки связаны одним z.\n")
    base = V["1:1"].groupby("d")["adj"].sum()
    daily = {}
    for nm in ("ШКАЛА 11:00", "ШКАЛА 11:45"):
        g = V[nm].groupby("d")["adj"].sum()
        daily[nm] = (g - base).dropna()
    daily["11:45 минус 11:00"] = (V["ШКАЛА 11:45"].groupby("d")["adj"].sum()
                                  - V["ШКАЛА 11:00"].groupby("d")["adj"].sum()).dropna()
    print(f"{'сравнение':>20} {'дней':>6} {'в день':>9} {'t':>6} {'1-я пол.':>9} "
          f"{'2-я пол.':>9} {'дней в +':>9}")
    print("-" * 74)
    for nm, x in daily.items():
        x1 = x[[d in first for d in x.index]]
        x2 = x[[d not in first for d in x.index]]
        print(f"{nm:>20} {len(x):>6} {x.mean():>+8.3f}% {tstat(x.to_numpy()):>+6.2f} "
              f"{x1.mean():>+8.3f}% {x2.mean():>+8.3f}% {(x > 0).mean() * 100:>8.0f}%")

    # ------------------------------------------------------------------
    hr("ОТКУДА РАЗНИЦА: z на 11:00 и на 11:45")
    zz = pd.DataFrame({k: zs[k].reindex(days) for k in CUTS})
    print(f"корреляция z11:00 и z11:45: {zz.corr().iloc[0, 1]:+.3f}")
    r0 = zz["z11:00"].map(al.scale_ratio) * np.sign(-zz["z11:00"])
    r1 = zz["z11:45"].map(al.scale_ratio) * np.sign(-zz["z11:45"])
    print(f"шкала совпала (доля и сторона) в {(r0 == r1).mean() * 100:.0f}% дней, "
          f"сторона перекоса перевернулась в "
          f"{(np.sign(zz['z11:00']) != np.sign(zz['z11:45'])).mean() * 100:.0f}% дней")
    print(f"|z| >= 1 (6:1): на 11:00 {(zz['z11:00'].abs() > 1).mean() * 100:.0f}% дней, "
          f"на 11:45 {(zz['z11:45'].abs() > 1).mean() * 100:.0f}%\n")

    print("Качество сигнала по корзинам |z|: покупка минус продажа, если z<0,")
    print("и наоборот - т.е. насколько сделка ПО сигналу лучше сделки ПРОТИВ.\n")
    print(f"{'корзина |z|':>12} " + "".join(f"{k:>22}" for k in CUTS))
    print("-" * 58)
    edges = [0, 0.25, 0.5, 0.75, 1.0, 9]
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        cells = []
        for k in CUTS:
            m = (S[k].abs() > lo_) & (S[k].abs() <= hi_)
            s = S[m]
            fav = np.where(s[k] < 0, s[1] - s[-1], s[-1] - s[1])
            fav = fav[~np.isnan(fav)]
            cells.append(f"{np.mean(fav):+.3f}% (n={len(fav)})" if len(fav) > 20 else "-")
        print(f"{f'{lo_}..{hi_}':>12} " + "".join(f"{c:>22}" for c in cells))

    # ------------------------------------------------------------------
    hr("ЗНАЧИМОСТЬ: перестановочный тест выигрыша ШКАЛЫ 11:45 к 1:1")
    print("z перемешивается между днями, сделки дня остаются вместе.\n")
    pos = {d: i for i, d in enumerate(days)}
    di = S["d"].map(pos).to_numpy()
    seq = S["seq"].to_numpy()
    R = {1: S[1].to_numpy(), -1: S[-1].to_numpy()}

    def gain(zarr: np.ndarray) -> float:
        z = zarr[di]
        sd = np.array([side_of(q, v) for q, v in zip(seq, z)])
        r = np.where(sd > 0, R[1], R[-1]) - sd * trend
        return np.nansum(r) / len(days)

    rng = np.random.default_rng(20260918)
    for k in CUTS:
        zv = zs[k].reindex(days).to_numpy()
        real = gain(zv) - gain(np.full(len(days), np.nan))
        sim = np.array([gain(rng.permutation(zv)) for _ in range(500)]) \
            - gain(np.full(len(days), np.nan))
        p = (sim >= real).mean()
        print(f"шкала {k}: выигрыш {real:+.3f}% в день, случайные медиана "
              f"{np.median(sim):+.3f}%, 95-й перц. {np.percentile(sim, 95):+.3f}%, p = {p:.3f}")

    # ------------------------------------------------------------------
    hr("ПОСЛЕДНИЕ 10 ДНЕЙ (с трендом, сумма % за день)")
    last = days[-10:]
    print(f"{'день':>11} {'z11:00':>7} {'z11:45':>7} {'1:1':>8} {'11:00':>8} {'11:45':>8}")
    for d in last:
        c = [V[n][V[n]["d"] == d]["ret"].sum() for n in V]
        print(f"{str(d):>11} {zs['z11:00'][d]:>+7.2f} {zs['z11:45'][d]:>+7.2f} "
              f"{c[0]:>+7.2f}% {c[1]:>+7.2f}% {c[2]:>+7.2f}%")
