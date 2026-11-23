"""Помогает ли сигнал РАССВЕТА выбирать сторону для ЗАСАДЫ.

Предложение: вместо механического чередования смещать доли сторон по z.
При z > +0.75 делать три продажи на одну покупку, при z < -0.75 наоборот.

Логика понятна: z предсказывает движение от 11:00 до закрытия, а ЗАСАДА
работает внутри этого окна. Если сигнал настоящий, наливы в сторону сигнала
должны быть заметно лучше наливов против него.

Проверяем ПРЯМО: к каждому наливу приписываем z того дня и смотрим, есть ли
взаимодействие. Никакого перевзвешивания долей на этом шаге - сначала надо
убедиться, что эффект вообще существует.

ВАЖНО ПРО ЗНАК. Прибыль позиции = side * (выход - вход): side=+1 покупка
зарабатывает на росте, side=-1 продажа на падении. Ровно здесь в отчётах
ЗАСАДЫ был перевёрнут знак, поэтому формула выписана явно.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.specs import SPECS  # noqa: E402

_s = importlib.util.spec_from_file_location("pm", ROOT / "scripts" / "ambush_postmortem.py")
pm = importlib.util.module_from_spec(_s)
pm.__name__ = "pm"
_s.loader.exec_module(pm)

LOOKBACK, HOLD = 60, pm.HOLD_MIN


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def daily_z(asset: str) -> pd.Series:
    """z-оценка утреннего дрейфа - ровно та же, что использует РАССВЕТ."""
    b = pd.read_parquet(ROOT / "data" / "cache" / f"{asset}_m1_front.parquet").copy()
    b["d"] = b["begin"].dt.date
    b["min"] = b["begin"].dt.hour * 60 + b["begin"].dt.minute
    m = b[(b["min"] >= 7 * 60) & (b["min"] <= 11 * 60)].groupby("d")
    day = pd.DataFrame({"p_open": m["close"].first(), "p_11": m["close"].last()}).dropna()
    day["drift"] = (day["p_11"] / day["p_open"] - 1) * 100
    past = day["drift"].shift(1)
    return ((day["drift"] - past.rolling(LOOKBACK, min_periods=20).mean())
            / past.rolling(LOOKBACK, min_periods=20).std())


if __name__ == "__main__":
    asset = (sys.argv[1] if len(sys.argv) > 1 else "COCOA").upper()
    spec = SPECS[asset]
    b = pm.load(asset, 1)
    z = daily_z(asset)

    # безусловный дрейф за удержание - вычитаем, чтобы общее падение какао
    # не выдавалось за качество сигнала
    okv, cl = b["ok"].to_numpy(), b["close"].to_numpy()
    idx = np.arange(len(b) - HOLD)
    el = okv[idx] & okv[idx + HOLD]
    drift = np.mean(cl[idx + HOLD][el] / cl[idx][el] - 1) * 100

    rows = []
    for side in (-1, 1):
        f = pm.fills(b, spec, 1, side=side)
        f["d"] = pd.to_datetime(f["date"]).dt.date
        f["z"] = f["d"].map(z)
        # прибыль позиции: side * (выход - вход), затем убираем общий дрейф
        f["ret"] = side * (f["px_exit"] - f["limit"]) / f["limit"] * 100 - side * drift
        f["side"] = side
        rows.append(f.dropna(subset=["z"]))
    a = pd.concat(rows, ignore_index=True)

    px = float(b["close"].iloc[-1])
    cost = spec.cost_pct(px, True, True)

    hr(f"{asset}: наливов {len(a)}, дней {a['d'].nunique()}, издержки {cost:.4f}%")
    print("Доходность без тренда, в % на сделку. Плюс = стратегия заработала.\n")

    edges = [-9, -1.0, -0.5, 0.0, 0.5, 1.0, 9]
    names = ["z<-1.0", "-1.0..-0.5", "-0.5..0", "0..0.5", "0.5..1.0", "z>1.0"]
    a["bucket"] = pd.cut(a["z"], edges, labels=names)

    print(f"{'корзина z':>12} {'сделок':>8} {'ПОКУПКИ':>10} {'n':>6} "
          f"{'ПРОДАЖИ':>10} {'n':>6} {'разница':>10}")
    print("-" * 70)
    for nm in names:
        s = a[a["bucket"] == nm]
        L = s[s["side"] == 1]["ret"]
        S = s[s["side"] == -1]["ret"]
        if len(L) < 20 or len(S) < 20:
            continue
        print(f"{nm:>12} {len(s):>8} {L.mean():>+9.3f}% {len(L):>6} "
              f"{S.mean():>+9.3f}% {len(S):>6} {L.mean() - S.mean():>+9.3f}%")

    hr("ЕСТЬ ЛИ ВЗАИМОДЕЙСТВИЕ: регрессия доходности на z отдельно по сторонам")
    print("Если сигнал работает, наклон у покупок должен быть ОТРИЦАТЕЛЬНЫМ")
    print("(чем ниже z, тем лучше покупка), а у продаж ПОЛОЖИТЕЛЬНЫМ.\n")
    for side, nm in ((1, "покупки"), (-1, "продажи")):
        s = a[a["side"] == side]
        x, y = s["z"].to_numpy(), s["ret"].to_numpy()
        n = len(x)
        bx = np.column_stack([np.ones(n), x])
        beta = np.linalg.lstsq(bx, y, rcond=None)[0]
        res = y - bx @ beta
        se = np.sqrt(np.diag(res @ res / (n - 2) * np.linalg.inv(bx.T @ bx)))
        print(f"{nm:>9}: наклон {beta[1]:+.4f}% на единицу z, t = {beta[1]/se[1]:+.2f}"
              f"   свободный член {beta[0]:+.3f}%")

    hr("ЧТО ДАЛО БЫ ПРЕДЛОЖЕННОЕ ПРАВИЛО 3:1 ПРИ ПОРОГЕ 0.75")
    print("Считаем средневзвешенную доходность при заданных долях сторон.\n")
    print(f"{'режим дня':>16} {'дней':>7} {'сделок':>8} {'сейчас 1:1':>12} "
          f"{'правило 3:1':>13} {'выигрыш':>10}")
    print("-" * 70)
    tot_now = tot_new = 0.0
    for lbl, mask, wL, wS in (
        ("z > +0.75", a["z"] > 0.75, 0.25, 0.75),
        ("|z| <= 0.75", a["z"].abs() <= 0.75, 0.5, 0.5),
        ("z < -0.75", a["z"] < -0.75, 0.75, 0.25),
    ):
        s = a[mask]
        L, S = s[s["side"] == 1]["ret"], s[s["side"] == -1]["ret"]
        if len(L) < 10 or len(S) < 10:
            continue
        now = 0.5 * L.mean() + 0.5 * S.mean()
        new = wL * L.mean() + wS * S.mean()
        tot_now += now * len(s)
        tot_new += new * len(s)
        print(f"{lbl:>16} {s['d'].nunique():>7} {len(s):>8} {now:>+11.3f}% "
              f"{new:>+12.3f}% {new - now:>+9.3f}%")
    print("-" * 70)
    print(f"{'ВСЕГО':>16} {'':>7} {len(a):>8} {tot_now/len(a):>+11.3f}% "
          f"{tot_new/len(a):>+12.3f}% {(tot_new-tot_now)/len(a):>+9.3f}%")
    print(f"\nиздержки круга {cost:.4f}% — вычитаются из обеих колонок одинаково")

    # ------------------------------------------------------------------
    hr("УСТОЙЧИВОСТЬ: тот же выигрыш при других порогах и долях")
    print("Порог 0.75 и доли 3:1 предложены заранее и не подбирались.")
    print("Если выигрыш реален, он не должен исчезать рядом.\n")
    print(f"{'порог':>8} " + "".join(f"{r:>12}" for r in ("2:1", "3:1", "4:1", "всё в одну")))
    print("-" * 58)
    for thr in (0.5, 0.75, 1.0, 1.25):
        cells = []
        for wl in (2 / 3, 0.75, 0.8, 1.0):
            gain = 0.0
            for sgn in (1, -1):
                m = (a["z"] * sgn) < -thr if sgn == 1 else (a["z"] * -sgn) > thr
                m = a["z"] < -thr if sgn == 1 else a["z"] > thr
                s = a[m]
                L, S = s[s["side"] == 1]["ret"], s[s["side"] == -1]["ret"]
                if len(L) < 10 or len(S) < 10:
                    continue
                w = (wl, 1 - wl) if sgn == 1 else (1 - wl, wl)
                now = 0.5 * L.mean() + 0.5 * S.mean()
                new = w[0] * L.mean() + w[1] * S.mean()
                gain += (new - now) * len(s)
            cells.append(f"{gain / len(a):+.4f}%")
        print(f"{thr:>8} " + "".join(f"{c:>12}" for c in cells))

    hr("ЗНАЧИМОСТЬ: перестановочный тест")
    print("Перемешиваем z между ДНЯМИ (сделки внутри дня остаются вместе).")
    print("Если выигрыш случаен, перемешанные данные дадут такой же часто.\n")

    def gain_of(zmap: dict) -> float:
        zz = a["d"].map(zmap)
        g = 0.0
        for sgn, wl in ((1, 0.75), (-1, 0.75)):
            m = zz < -0.75 if sgn == 1 else zz > 0.75
            s = a[m]
            L, S = s[s["side"] == 1]["ret"], s[s["side"] == -1]["ret"]
            if len(L) < 10 or len(S) < 10:
                continue
            w = (wl, 1 - wl) if sgn == 1 else (1 - wl, wl)
            g += (w[0] * L.mean() + w[1] * S.mean()
                  - 0.5 * L.mean() - 0.5 * S.mean()) * len(s)
        return g / len(a)

    days = sorted(a["d"].unique())
    zvals = [z.get(d, np.nan) for d in days]
    real = gain_of(dict(zip(days, zvals)))
    rng = np.random.default_rng(20260914)
    sim = [gain_of(dict(zip(days, rng.permutation(zvals)))) for _ in range(2000)]
    sim = np.array(sim)
    p = (sim >= real).mean()
    print(f"фактический выигрыш : {real:+.4f}%")
    print(f"случайные: медиана {np.median(sim):+.4f}%, "
          f"95-й перцентиль {np.percentile(sim, 95):+.4f}%")
    print(f"p-значение = {p:.3f}   "
          f"{'ЗНАЧИМО' if p < 0.05 else 'НЕ значимо — неотличимо от случайности'}")

    hr("ЦЕНА СВЯЗЫВАНИЯ: насколько стратегии перестают быть независимыми")
    print("Сейчас РАССВЕТ и ЗАСАДА не связаны: у ЗАСАДЫ нет сигнала вообще.")
    print("Смещение долей по z делает их зависимыми — в день, когда сигнал")
    print("ошибается, проигрывают обе. На сделку это не видно, видно на портфеле.\n")

    # дневная доходность ЗАСАДЫ при обеих схемах
    def daily_ret(w_by_z) -> pd.Series:
        out = {}
        for d, g in a.groupby("d"):
            zz = g["z"].iloc[0]
            wl = w_by_z(zz)
            L, S = g[g["side"] == 1]["ret"], g[g["side"] == -1]["ret"]
            if L.empty or S.empty:
                continue
            out[d] = wl * L.mean() + (1 - wl) * S.mean()
        return pd.Series(out)

    now = daily_ret(lambda zz: 0.5)
    new = daily_ret(lambda zz: 0.75 if zz < -0.75 else (0.25 if zz > 0.75 else 0.5))

    # дневная доходность РАССВЕТА: вход 11:00 против дрейфа, выход на закрытии
    b2 = pd.read_parquet(ROOT / "data" / "cache" / f"{asset}_m1_front.parquet").copy()
    b2["d"] = b2["begin"].dt.date
    b2["min"] = b2["begin"].dt.hour * 60 + b2["begin"].dt.minute
    m = b2[(b2["min"] >= 7 * 60) & (b2["min"] <= 11 * 60)].groupby("d")
    day = pd.DataFrame({"p_11": m["close"].last(),
                        "p_close": b2.groupby("d")["close"].last()}).dropna()
    day["z"] = z
    day["side"] = np.where(day["z"] > 1, -1, np.where(day["z"] < -1, 1, 0))
    day["ret"] = day["side"] * (day["p_close"] / day["p_11"] - 1) * 100
    dawn = day[day["side"] != 0]["ret"]

    for nm, s in (("сейчас 1:1", now), ("правило 3:1", new)):
        j = pd.concat([s.rename("ambush"), dawn.rename("dawn")], axis=1).dropna()
        c = j["ambush"].corr(j["dawn"])
        print(f"{nm:>13}: корреляция дневных результатов с РАССВЕТОМ "
              f"{c:+.3f}  (общих дней {len(j)})")
    print()
    j = pd.concat([now.rename("now"), new.rename("new"), dawn.rename("dawn")],
                  axis=1).dropna()
    for nm, col in (("сейчас 1:1", "now"), ("правило 3:1", "new")):
        port = j[col] + j["dawn"]
        print(f"{nm:>13}: портфель из двух стратегий — средняя {port.mean():+.3f}%, "
              f"ст.откл {port.std(ddof=1):.3f}%, Sharpe {port.mean()/port.std(ddof=1)*np.sqrt(252):.2f}")
