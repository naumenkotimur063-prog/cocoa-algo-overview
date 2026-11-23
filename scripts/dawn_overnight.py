"""Добавляет ли ночной дрейф что-то к сигналу РАССВЕТА.

Сейчас дрейф считается только по утру: закрытие бара 07:00 -> закрытие бара
10:59. Ночной гэп от вечернего закрытия до утра в него не входит.

Сравниваем определения дрейфа:

  А  07:00 -> 11:00                       (текущее)
  Б  вечернее закрытие 23:49 -> 11:00     (утро + ночной гэп)
  В  20:30 накануне -> 11:00              (от закрытия ICE: всё слепое окно)

и отдельно регрессию движения после 11:00 на z утра и z ночного гэпа вместе -
чтобы понять, несёт ли гэп СОБСТВЕННУЮ информацию, а не просто повторяет утро.

Дни, когда фронтальный контракт сменился между вчера и сегодня, исключаются:
гэп между разными контрактами - это разница в сроках поставки, а не движение.

    python scripts/dawn_overnight.py COCOA
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.specs import SPECS  # noqa: E402

LOOKBACK, MINP = 60, 20
THRESHOLDS = (0.75, 1.0)


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def build(asset: str) -> pd.DataFrame:
    b = pd.read_parquet(ROOT / "data" / "cache" / f"{asset}_m1_front.parquet")
    b = b.sort_values("begin").reset_index(drop=True)
    b["d"] = b["begin"].dt.normalize()
    m = b["begin"].dt.hour * 60 + b["begin"].dt.minute

    def last_before(mask):
        g = b[mask].groupby("d")
        return g["close"].last(), g["secid"].last()

    p0700 = b[(m >= 7 * 60)].groupby("d")["close"].first()
    p11, sec11 = last_before((m >= 7 * 60) & (m < 11 * 60))
    p2030, sec2030 = last_before(m < 20 * 60 + 30)
    pclose = b.groupby("d")["close"].last()
    secclose = b.groupby("d")["secid"].last()

    d = pd.DataFrame({"p0700": p0700, "p11": p11, "sec": sec11, "p2030": p2030,
                      "sec2030": sec2030, "pclose": pclose, "secclose": secclose}).dropna()
    d["prev_close"] = d["pclose"].shift(1)
    d["prev_2030"] = d["p2030"].shift(1)
    same = (d["secclose"].shift(1) == d["sec"]) & (d["sec2030"].shift(1) == d["sec"])
    d = d[same].copy()

    d["drift_A"] = (d["p11"] / d["p0700"] - 1) * 100
    d["drift_B"] = (d["p11"] / d["prev_close"] - 1) * 100
    d["drift_C"] = (d["p11"] / d["prev_2030"] - 1) * 100
    d["gap"] = (d["p0700"] / d["prev_close"] - 1) * 100
    d["fwd"] = (d["pclose"] / d["p11"] - 1) * 100
    for col in ("drift_A", "drift_B", "drift_C", "gap"):
        past = d[col].shift(1)
        d["z_" + col] = ((d[col] - past.rolling(LOOKBACK, MINP).mean())
                         / past.rolling(LOOKBACK, MINP).std())
    return d.dropna(subset=["z_drift_A", "z_drift_B", "z_drift_C", "z_gap"])


def strat(d: pd.DataFrame, zcol: str, thr: float, cost: float) -> pd.Series:
    z = d[zcol]
    side = np.where(z > thr, -1, np.where(z < -thr, 1, 0))
    return pd.Series(side * d["fwd"] - np.abs(side) * cost, index=d.index)


def ols_t(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    se = np.sqrt(np.diag(res @ res / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
    return beta[1:], (beta / se)[1:]


if __name__ == "__main__":
    asset = (sys.argv[1] if len(sys.argv) > 1 else "COCOA").upper()
    spec = SPECS[asset]
    d = build(asset)
    cost = spec.cost_pct(float(d["pclose"].iloc[-1]))
    rng = np.random.default_rng(11)

    hr(f"{asset}: дней {len(d)} (без дней смены контракта), издержки {cost:.4f}%")
    print(f"ст.откл: утро {d['drift_A'].std():.2f}%, ночной гэп {d['gap'].std():.2f}%, "
          f"утро+гэп {d['drift_B'].std():.2f}%, от 20:30 {d['drift_C'].std():.2f}%")
    print(f"корреляция z утра и z гэпа: {d['z_drift_A'].corr(d['z_gap']):+.3f}")

    hr("1. НЕСЁТ ЛИ ГЭП СОБСТВЕННУЮ ИНФОРМАЦИЮ")
    print("Регрессия движения 11:00 -> закрытие. Отрицательный t = откат.\n")
    y = d["fwd"].to_numpy()
    for lbl, cols in (("только утро", ["z_drift_A"]), ("только гэп", ["z_gap"]),
                      ("утро + гэп вместе", ["z_drift_A", "z_gap"])):
        b_, t_ = ols_t(y, d[cols].to_numpy())
        print(f"  {lbl:>20}: " + "   ".join(f"{c[2:]}: t={t:+.2f}" for c, t in zip(cols, t_)))

    hr("2. СТРАТЕГИЯ ПРИ РАЗНЫХ ОПРЕДЕЛЕНИЯХ ДРЕЙФА")
    print(f"{'дрейф':>22} {'порог':>6} {'сделок':>7} {'итог':>8} {'Sharpe':>7} "
          f"{'1-е 60%':>8} {'посл.40%':>9} {'vs случ.':>9}")
    print("-" * 82)
    names = {"z_drift_A": "А 07:00->11:00", "z_drift_B": "Б 23:49->11:00",
             "z_drift_C": "В 20:30->11:00"}
    fwd = d["fwd"].to_numpy()
    for zc, nm in names.items():
        for thr in THRESHOLDS:
            s = strat(d, zc, thr, cost)
            k = int(len(s) * 0.6)
            act = (s != 0).to_numpy()
            tot = [np.sum(np.where(act, rng.choice([-1, 1], len(s)) * fwd - cost, 0))
                   for _ in range(2000)]
            sh = s.mean() / s.std() * np.sqrt(252)
            print(f"{nm:>22} {thr:>6} {int(act.sum()):>7} {s.sum():>+7.1f}% {sh:>7.2f} "
                  f"{s.iloc[:k].sum():>+7.1f}% {s.iloc[k:].sum():>+8.1f}% "
                  f"{(np.array(tot) < s.sum()).mean() * 100:>8.1f}%")

    hr("3. ЧТО ДЕЛАЕТ ГЭП В ДНИ СИГНАЛА (порог 0.75 по утру)")
    s = d[d["z_drift_A"].abs() > 0.75].copy()
    s["side"] = np.where(s["z_drift_A"] > 0, -1, 1)
    s["ret"] = s["side"] * s["fwd"] - cost
    s["gap_agrees"] = np.sign(s["gap"]) == np.sign(s["drift_A"])
    for lbl, g in (("гэп в ту же сторону, что утро", s[s["gap_agrees"]]),
                   ("гэп в обратную сторону", s[~s["gap_agrees"]])):
        t = g["ret"].mean() / (g["ret"].std() / np.sqrt(len(g))) if len(g) > 2 else float("nan")
        print(f"  {lbl:>32}: сделок {len(g):>3}, средняя {g['ret'].mean():+.3f}%, "
              f"итог {g['ret'].sum():+.1f}%, t={t:+.2f}")
