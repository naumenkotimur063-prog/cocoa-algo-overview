"""Разбор пассивной продажи: эффект был реальным или артефактом исполнения?

Вчера стратегия закрыта по двум причинам. Первая (семейство сахар/сок) бьёт
по ОБЪЯСНЕНИЮ, а не по эффекту - этого мало. Вторая (переворот знака при
агрегировании) не была закоммичена и не воспроизводима. Здесь и то и другое
проверяется заново, плюс главный тест, которого не было вовсе.

Главный тест - РАЗЛОЖЕНИЕ прибыли на две части:

    PnL(t) = (limit - close[j])  +  (close[j] - close[j+t])
             ~~~~~~~~~~~~~~~~~~     ~~~~~~~~~~~~~~~~~~~~~~~
             мгновенная: разрыв     реальный откат: движение
             между нашей ценой      от НАБЛЮДАЕМОЙ цены после
             и первым же принтом    налива и до выхода

Первая часть существует только в симуляции: мы объявляем себя исполненными,
потому что high дотянулся до уровня, и тут же считаем прибылью то, что
следующий принт ниже. Это прыжок между bid и ask, а не движение рынка.

Вторая часть - настоящая. Если она около нуля, стратегии нет независимо
от того, что показывают сахар и сок.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.specs import SPECS  # noqa: E402

CACHE = ROOT / "data" / "cache"
LIQ = (11 * 60 + 45, 20 * 60 + 30)      # ICE открыт
OFFSET_PCT = 0.4                         # отступ заявки, % от цены
HOLD_MIN = 60                            # удержание, минуты


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def load(asset: str, step: int) -> pd.DataFrame:
    name = f"{asset}_m1_front" if step == 1 else f"{asset}_m{step}"
    b = pd.read_parquet(CACHE / f"{name}.parquet").sort_values("begin")
    b = b.reset_index(drop=True)
    b["min"] = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    b["gap"] = b["begin"].diff().dt.total_seconds() / 60
    b["ok"] = (b["min"] >= LIQ[0]) & (b["min"] < LIQ[1]) & (b["gap"] <= step * 5)
    return b


def fills(b: pd.DataFrame, spec, step: int, side: int = -1,
          through: int = 1) -> pd.DataFrame:
    """Наливы по правилу «прошли уровень насквозь на тик».

    Окно ожидания и удержание задаются в МИНУТАХ и переводятся в бары, чтобы
    минутки и десятиминутки меряли один и тот же горизонт, а не одинаковое
    число баров (в этом была возможная ошибка вчерашнего прогона).
    """
    wait = HOLD_MIN // step
    hold = HOLD_MIN // step
    ref = b["close"].to_numpy()
    hi, lo = b["high"].to_numpy(), b["low"].to_numpy()
    ok = b["ok"].to_numpy()
    tick, n = spec.tick, len(b)
    limit_all = ref * (1 + side * -OFFSET_PCT / 100)   # продажа выше цены

    out, i = [], 0
    while i < n - wait - hold - 1:
        if not ok[i]:
            i += 1
            continue
        w = slice(i + 1, i + 1 + wait)
        if not ok[w].all():
            i += 1
            continue
        lim = limit_all[i]
        deep = through * tick
        hit = (hi[w] >= lim + deep) if side < 0 else (lo[w] <= lim - deep)
        if not hit.any():
            i += 1
            continue
        j = i + 1 + int(np.argmax(hit))
        e = j + hold
        if e >= n or not ok[j:e + 1].all():
            i = j + 1
            continue
        out.append({"i": i, "j": j, "limit": lim, "ref": ref[i],
                    "px_fill": ref[j], "px_exit": ref[e],
                    "vol": b["volume"].to_numpy()[j],
                    "date": b["begin"].iloc[j]})
        i = e + 1
    return pd.DataFrame(out)


def pct(x: np.ndarray) -> tuple[float, float]:
    """Среднее в % и t-статистика."""
    m, s, n = np.mean(x), np.std(x, ddof=1), len(x)
    return m, m / (s / np.sqrt(n))


if __name__ == "__main__":
    asset = (sys.argv[1] if len(sys.argv) > 1 else "COCOA").upper()
    spec = SPECS[asset]

    hr(f"1. ВОСПРОИЗВЕДЕНИЕ: {asset}, продажа, отступ {OFFSET_PCT}%, "
       f"удержание {HOLD_MIN} мин")
    print("Горизонты выровнены в МИНУТАХ, а не в барах.\n")
    print(f"{'данные':>14} {'наливов':>9} {'валовая':>10} {'t':>8}")
    print("-" * 46)
    store = {}
    for step in (1, 10):
        b = load(asset, step)
        f = fills(b, spec, step)
        if f.empty:
            continue
        r = (f["limit"] - f["px_exit"]) / f["limit"] * 100
        m, t = pct(r.to_numpy())
        store[step] = (b, f)
        print(f"{f'{step}-минутки':>14} {len(f):>9,} {m:>+9.3f}% {t:>+8.2f}")

    b, f = store[1]
    pv = spec.point_value

    hr("2. ГЛАВНЫЙ ТЕСТ: разложение прибыли (минутки, руб/контракт)")
    print("instant = (наша цена - первый наблюдаемый принт после налива)")
    print("реальный откат = (тот принт - цена выхода)\n")
    instant = (f["limit"] - f["px_fill"]) * pv
    real = (f["px_fill"] - f["px_exit"]) * pv
    total = (f["limit"] - f["px_exit"]) * pv
    for lbl, x in (("ВСЕГО", total), ("  instant (симуляция)", instant),
                   ("  реальный откат", real)):
        m, t = pct(x.to_numpy())
        print(f"{lbl:>22} {m:>+9.2f} руб   t={t:>+7.2f}   "
              f"доля {m / total.mean() * 100:>5.0f}%")

    hr("3. КАК ПРИБЫЛЬ НАКАПЛИВАЕТСЯ ВО ВРЕМЕНИ (минутки, руб/контракт)")
    print("Если весь эффект появляется на нулевой минуте - это не откат рынка,")
    print("а разрыв между выдуманной ценой налива и реальным принтом.\n")
    close = b["close"].to_numpy()
    n = len(b)
    print(f"{'мин после налива':>18} {'PnL от limit':>14} {'t':>8} "
          f"{'PnL от принта':>15} {'t':>8}")
    print("-" * 68)
    for t_min in (0, 1, 2, 3, 5, 10, 20, 30, 45, 60):
        idx = (f["j"] + t_min).to_numpy()
        good = idx < n
        px = close[idx[good]]
        a, ta = pct(((f["limit"].to_numpy()[good] - px) * pv))
        c, tc = pct(((f["px_fill"].to_numpy()[good] - px) * pv))
        print(f"{t_min:>16} м {a:>+13.2f} {ta:>+8.2f} {c:>+14.2f} {tc:>+8.2f}")

    hr("4. ЗАВИСИМОСТЬ ОТ ЛИКВИДНОСТИ БАРА НАЛИВА")
    print("Артефакт bid/ask сильнее там, где сделок мало.\n")
    q = f["vol"].quantile([0, 1 / 3, 2 / 3, 1.0]).values
    for lbl, a_, c_ in zip(("тонкие", "средние", "плотные"), q[:-1], q[1:]):
        s = f[(f["vol"] >= a_) & (f["vol"] <= c_)]
        if len(s) < 30:
            continue
        mi, _ = pct(((s["limit"] - s["px_fill"]) * pv).to_numpy())
        mr, tr = pct(((s["px_fill"] - s["px_exit"]) * pv).to_numpy())
        print(f"{lbl:>8}: объём {s['vol'].median():>6,.0f}   "
              f"instant {mi:>+6.2f} руб   реальный откат {mr:>+6.2f} руб "
              f"(t={tr:+.2f})")

    hr("5. ИЗДЕРЖКИ ДЛЯ СРАВНЕНИЯ")
    px_last = float(b["close"].iloc[-1])
    print(f"полностью пассивно {spec.cost_rt(px_last, True, True):.2f} руб, "
          f"вход пассивно / выход по рынку "
          f"{spec.cost_rt(px_last, maker_in=True):.2f} руб")

    # ------------------------------------------------------------------
    hr("6. КОНТРОЛЬ НА ТРЕНД И ОБРАТНАЯ СТОРОНА")
    print("Какао упало на треть за период: короткая позиция зарабатывает сама")
    print("по себе. Вычитаем безусловный дрейф за то же удержание и проверяем")
    print("покупку - если эффект в тренде, покупка будет зеркально убыточна.\n")

    hold_b = HOLD_MIN
    cl = b["close"].to_numpy()
    okv = b["ok"].to_numpy()
    idx = np.arange(len(b) - hold_b)
    elig = okv[idx] & okv[idx + hold_b]
    drift = np.mean(cl[idx + hold_b][elig] / cl[idx][elig] - 1) * 100
    print(f"Безусловный дрейф за {HOLD_MIN} мин: {drift:+.4f}%  "
          f"(по {elig.sum():,} барам)\n")

    cost_pass = spec.cost_pct(px_last, True, True)
    cost_mix = spec.cost_pct(px_last, maker_in=True)
    print(f"{'сторона':>10} {'наливов':>9} {'валовая':>10} {'t':>7} "
          f"{'без тренда':>12} {'t':>7} {'чистая пассив':>15} {'чистая рынок':>14}")
    print("-" * 92)
    for side, lbl in ((-1, "продажа"), (1, "покупка")):
        g = fills(b, spec, 1, side=side)
        raw = (side * (g["px_exit"] - g["limit"]) / g["limit"] * 100).to_numpy()
        adj = raw - side * drift
        m, t = pct(raw)
        ma, ta = pct(adj)
        print(f"{lbl:>10} {len(g):>9,} {m:>+9.3f}% {t:>+7.2f} "
              f"{ma:>+11.3f}% {ta:>+7.2f} {ma - cost_pass:>+14.3f}% "
              f"{ma - cost_mix:>+13.3f}%")
    print(f"\nиздержки: полностью пассивно {cost_pass:.3f}%, "
          f"вход пассивно / выход по рынку {cost_mix:.3f}%")

    hr("7. УСТОЙЧИВОСТЬ ПО ПОЛОВИНАМ ВЫБОРКИ (продажа, без тренда)")
    g = fills(b, spec, 1, side=-1)
    raw = ((g["limit"] - g["px_exit"]) / g["limit"] * 100).to_numpy()
    half = len(g) // 2
    for lbl, sl in (("первая половина", slice(0, half)),
                    ("вторая половина", slice(half, None))):
        sub = g.iloc[sl]
        d0, d1 = sub["date"].iloc[0], sub["date"].iloc[-1]
        i0 = idx[elig][(idx[elig] >= sub["j"].min()) & (idx[elig] <= sub["j"].max())]
        dr = np.mean(cl[i0 + hold_b] / cl[i0] - 1) * 100 if len(i0) else np.nan
        m, t = pct(raw[sl] + dr)
        print(f"{lbl}: {d0:%Y-%m-%d}..{d1:%Y-%m-%d}  наливов {len(sub):,}  "
              f"дрейф {dr:+.4f}%  без тренда {m:+.3f}% (t={t:+.2f})  "
              f"чистая {m - cost_pass:+.3f}%")

    hr("8. ЗАПАС НА ОЧЕРЕДЬ В СТАКАНЕ")
    print("Симуляция считает нас исполненными, если цена прошла уровень на 1 тик.")
    print("Если перед нами стояла очередь, нужен более глубокий проход. Смотрим,")
    print("выживает ли эффект при требовании пройти на 1, 3, 5, 10 тиков.")
    print()
    print(f"{'проход':>8} {'наливов':>9} {'без тренда':>12} {'t':>8} {'чистая':>10}")
    print("-" * 52)
    for thr in (1, 3, 5, 10):
        g = fills(b, spec, 1, side=-1, through=thr)
        if len(g) < 100:
            print(f"{thr:>6} т {len(g):>9,}   мало наливов")
            continue
        raw = ((g["limit"] - g["px_exit"]) / g["limit"] * 100).to_numpy()
        m, t = pct(raw + drift)
        print(f"{thr:>6} т {len(g):>9,} {m:>+11.3f}% {t:>+8.2f} "
              f"{m - cost_pass:>+9.3f}%")
