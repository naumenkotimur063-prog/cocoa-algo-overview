"""Добавляет ли базис что-то к сигналу по кофе.

У какао базис не выжил: он считается как ICE / 1000 * USDRUB, и после
устранения заглядывания в будущее через курс доллара значимость упала
с t=-2.61 до t=-1.21.

У кофе ситуация принципиально иная. На Мосбирже он котируется СРАЗУ
в долларах за фунт, как и на ICE, поэтому справедливая цена - это цена ICE
без всякого пересчёта:

    fair (USD/фунт) = KC=F (центы/фунт) / 100

Валютной ноги нет вообще. Значит нет ни источника утечки, ни шума от
неточности курса на 11:00. Возможно, у какао базис умер именно из-за
валютной компоненты, а не из-за отсутствия эффекта - тогда на кофе он
должен работать.

Проверяем честно: базис отдельно, дрейф отдельно, и оба в одной регрессии.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.specs import SPECS  # noqa: E402

RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
LOOKBACK = 60


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def yahoo(symbol: str, rng: str, interval: str) -> pd.DataFrame:
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                     params={"range": rng, "interval": interval},
                     headers=UA, timeout=60)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "ts": pd.to_datetime(res["timestamp"], unit="s", utc=True),
        "close": q["close"],
    }).dropna()
    df["ts_msk"] = df["ts"].dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
    return df


def tstat(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    c = np.corrcoef(x, y)[0, 1]
    return c, c * np.sqrt((len(x) - 2) / max(1e-12, 1 - c**2))


def ols(sub: pd.DataFrame, cols: list[str], target: str) -> str:
    y = sub[target].to_numpy()
    X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy() for c in cols])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    se = np.sqrt(np.diag(res @ res / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
    parts = "  ".join(f"{c}: t={beta[i + 1] / se[i + 1]:+.2f}"
                      for i, c in enumerate(cols))
    return f"{parts}   R^2={1 - res.var() / y.var():.3f}"


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)

    hr("1. ДАННЫЕ")
    d = pd.read_parquet(PROC / "coffee_daily.parquet")
    d["date"] = pd.to_datetime(d["date"])
    print(f"Мосбиржа: {len(d)} дней, {d['date'].min():%Y-%m-%d} .. "
          f"{d['date'].max():%Y-%m-%d}, цена {d['p_close'].iloc[-1]:.3f} USD/фунт")

    ice = yahoo("KC=F", "2y", "1d")
    ice.to_parquet(RAW / "ice_coffee_d1.parquet", index=False)
    ice["date"] = ice["ts_msk"].dt.normalize()
    print(f"ICE KC=F: {len(ice)} дней, последняя {ice['close'].iloc[-1]:.2f} "
          f"центов/фунт = {ice['close'].iloc[-1] / 100:.3f} USD/фунт")

    # вчерашнее закрытие ICE - то, что известно рынку в 11:00
    prev = ice.groupby("date")["close"].last().shift(1).rename("ice_prev").reset_index()
    m = d.merge(prev, on="date", how="left")
    m["ice_prev"] = m["ice_prev"].ffill()
    m["fair"] = m["ice_prev"] / 100.0          # центы -> доллары, курс не нужен
    m["basis"] = (m["p_11"] / m["fair"] - 1) * 100

    hr("2. ПРОВЕРКА ВЫРАВНИВАНИЯ (сдвиг дат создал бы ложный сигнал)")
    m["r_moex"] = m["p_close"].pct_change() * 100
    m["r_ice"] = (m["ice_prev"] / m["ice_prev"].shift(1) - 1) * 100
    for sh in (-1, 0, 1, 2):
        c = m["r_moex"].corr(m["r_ice"].shift(sh))
        print(f"    сдвиг ICE на {sh:+d} дн: {c:+.3f}")
    print("\n  ICE отстаёт на день по построению (берём вчерашнее закрытие),")
    print("  поэтому максимум ожидается на сдвиге +1, а не 0.")

    hr("3. БАЗИС: ВЕЛИЧИНА И ПОВЕДЕНИЕ")
    print(f"среднее {m['basis'].mean():+.2f}%   медиана {m['basis'].median():+.2f}%   "
          f"ст.откл {m['basis'].std():.2f}%")
    print(f"размах от {m['basis'].min():+.2f}% до {m['basis'].max():+.2f}%")

    past = m["basis"].shift(1)
    m["dev"] = m["basis"] - past.rolling(LOOKBACK, min_periods=20).mean()
    print(f"\nотклонение от нормы за {LOOKBACK} дней: "
          f"ст.откл {m['dev'].std():.2f}%")
    print(f"автокорреляция отклонения, лаг 1: {m['dev'].autocorr(1):+.3f}")

    hr("4. ГЛАВНОЕ: ПРЕДСКАЗЫВАЕТ ЛИ БАЗИС ДВИЖЕНИЕ ПОСЛЕ 11:00")
    sub = m[["dev", "drift", "fwd"]].dropna()
    print(f"Дней с полными данными: {len(sub)}\n")

    for name, col in (("отклонение базиса", "dev"), ("утренний дрейф", "drift")):
        c, t = tstat(sub[col].to_numpy(), sub["fwd"].to_numpy())
        print(f"  {name:>20}: corr {c:+.3f}  t = {t:+.2f}  "
              f"{'ЗНАЧИМО' if abs(t) > 2 else 'шум'}")

    print(f"\nКорреляция базиса с дрейфом: {sub['dev'].corr(sub['drift']):+.3f}")
    print("(если близка к нулю - сигналы независимы и могут складываться)\n")

    print("  " + "только базис        " + ols(sub, ["dev"], "fwd"))
    print("  " + "только дрейф        " + ols(sub, ["drift"], "fwd"))
    print("  " + "оба вместе          " + ols(sub, ["dev", "drift"], "fwd"))

    hr("5. ГРУППЫ ПО ОТКЛОНЕНИЮ БАЗИСА")
    q = sub.copy()
    q["bucket"] = pd.qcut(q["dev"], 5, labels=["1 дёшев", "2", "3", "4", "5 дорог"])
    print(f"{'группа':>10} {'дней':>6} {'сред.откл':>11} {'движение 11->закр':>19}")
    print("-" * 50)
    for name, g in q.groupby("bucket", observed=True):
        print(f"{str(name):>10} {len(g):>6} {g['dev'].mean():>10.2f}% "
              f"{g['fwd'].mean():>18.2f}%")

    m.to_parquet(PROC / "coffee_basis.parquet", index=False)
    print(f"\nсохранено -> {PROC / 'coffee_basis.parquet'}")
