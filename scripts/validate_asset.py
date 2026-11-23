"""Полная проверка стратегии на произвольном инструменте.

    python scripts/validate_asset.py COFFEE

Тот же путь, что прошло какао, без упрощений:
  1. минутные данные по всем контрактам, склейка по фронтальному
  2. оценка спреда независимыми методами
  3. значимость сигнала с контролем на обычный откат
  4. бэктест с разделением на первые 60% и последние 40%
  5. сравнение со случайной стороной
  6. сетка устойчивости по четырём параметрам

Издержки берутся из src/specs.py по фактической спецификации контракта,
а не по аналогии с какао: у кофе номинал вдвое меньше при том же шаге цены.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import iss  # noqa: E402
from src.specs import SPECS  # noqa: E402

CACHE = ROOT / "data" / "cache"
PROC = ROOT / "data" / "processed"
MONTH_CODES = "FGHJKMNQUVXZ"
START, END = "2024-09-01", "2027-12-31"
ICE_OPEN_HOUR = 11
LOOKBACK, ENTRY_Z = 60, 1.0


def hr(t: str) -> None:
    print(f"\n{'=' * 76}\n{t}\n{'=' * 76}")


def load_m1(asset: str) -> pd.DataFrame:
    """Минутки фронтального контракта. Кэшируется - повторный запуск мгновенный."""
    cached = CACHE / f"{asset}_m1_front.parquet"
    if cached.exists():
        return pd.read_parquet(cached)

    spec = SPECS[asset]
    frames = []
    for y in "4567":
        for m in MONTH_CODES:
            secid = f"{spec.prefix}{m}{y}"
            if iss.candles(secid, START, END, iss.D1).empty:
                continue
            df = iss.candles(secid, START, END, iss.M1)
            if not df.empty:
                frames.append(df)
                print(f"    {secid}: {len(df):>7} минуток")

    bars = pd.concat(frames, ignore_index=True)
    bars["date"] = bars["begin"].dt.normalize()
    daily = bars.groupby(["date", "secid"], as_index=False)["volume"].sum()
    front = daily.loc[daily.groupby("date")["volume"].idxmax(), ["date", "secid"]]
    bars = bars.merge(front, on=["date", "secid"]).sort_values("begin")
    CACHE.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(cached, index=False)
    return bars


def daily_table(bars: pd.DataFrame) -> pd.DataFrame:
    """Точка 11:00 - строго последняя минутка ДО открытия ICE."""
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    # строго до 11:00: бар 11:00 закрывается в 11:00:59 (см. src/strategy.py)
    gm = bars[mins < ICE_OPEN_HOUR * 60].groupby("date")
    gd = bars.groupby("date")

    d = pd.DataFrame({
        "secid": gm["secid"].last(),
        "p_open": gm["close"].first(), "p_11": gm["close"].last(),
        "p_14": bars[mins <= 14 * 60].groupby("date")["close"].last(),
        "p_18": bars[mins <= 18 * 60].groupby("date")["close"].last(),
        "p_close": gd["close"].last(),
        "vol_morning": gm["volume"].sum(), "vol_day": gd["volume"].sum(),
    }).dropna(subset=["p_open", "p_11", "p_close"])

    d["drift"] = (d["p_11"] / d["p_open"] - 1) * 100
    d["fwd"] = (d["p_close"] / d["p_11"] - 1) * 100
    # Прошлое движение считаем ДО цены на 11:00, а не до закрытия. Вариант
    # p_close.pct_change(5) включал бы сегодняшнее закрытие - то есть конечную
    # точку самой предсказываемой величины fwd, и контроль сравнивал бы
    # будущее с самим собой (это давало t=+9.94, чего быть не может).
    d["past5"] = (d["p_11"] / d["p_close"].shift(5) - 1) * 100
    return d.reset_index()


def spread_estimate(bars: pd.DataFrame, asset: str) -> None:
    hr("2. ОЦЕНКА СПРЕДА")
    spec = SPECS[asset]
    d = bars[bars["volume"] > 0].copy()
    d["hl_ticks"] = (d["high"] - d["low"]) / spec.tick

    r = (d["close"].diff() * spec.point_value).dropna()
    cov = r.autocorr(1) * r.var()
    roll = 2 * np.sqrt(-cov) if cov < 0 else float("nan")
    print(f"Roll (завышает):            {roll:6.2f} руб = "
          f"{roll / spec.tick_value:.1f} тика")

    quiet = d[d["volume"] <= 5]["hl_ticks"]
    print(f"Тихие минуты (<=5 контр.):  медиана {quiet.median():.1f} тика, "
          f"75-й перц. {quiet.quantile(0.75):.1f}, 90-й {quiet.quantile(0.9):.1f}")
    px = float(bars["close"].iloc[-1])
    print(f"\nПринятая модель издержек:   {spec.cost_rt(px):.2f} руб/контракт "
          f"за круг (агрессивно в обе стороны, спред 1 тик за круг)")


def significance(d: pd.DataFrame) -> None:
    hr("3. ЗНАЧИМОСТЬ СИГНАЛА")
    sub = d[["drift", "fwd", "past5"]].dropna()
    c = sub["drift"].corr(sub["fwd"])
    t = c * np.sqrt((len(sub) - 2) / max(1e-12, 1 - c**2))
    print(f"Дней: {len(sub)}   corr(дрейф, движение после 11:00) = {c:+.3f}   "
          f"t = {t:+.2f}   {'ЗНАЧИМО' if abs(t) > 2 else 'шум'}")
    print("Наблюдения не перекрываются (одно на день), поправка не нужна.\n")

    y = sub["fwd"].to_numpy()
    for label, cols in (("только дрейф        ", ["drift"]),
                        ("только прошлое движ.", ["past5"]),
                        ("оба вместе          ", ["drift", "past5"])):
        X = np.column_stack([np.ones(len(sub))] + [sub[c_].to_numpy() for c_ in cols])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        res = y - X @ beta
        se = np.sqrt(np.diag(res @ res / (len(y) - X.shape[1])
                             * np.linalg.inv(X.T @ X)))
        parts = "  ".join(f"{c_}: t={beta[i + 1] / se[i + 1]:+.2f}"
                          for i, c_ in enumerate(cols))
        print(f"  {label} {parts}   R^2={1 - res.var() / y.var():.3f}")


def strat(d: pd.DataFrame, z_thr: float, lb: int, exit_col: str,
          cost_pct: float) -> pd.Series:
    past = d["drift"].shift(1)
    z = (d["drift"] - past.rolling(lb, min_periods=20).mean()) \
        / past.rolling(lb, min_periods=20).std()
    side = np.where(z > z_thr, -1, np.where(z < -z_thr, 1, 0))
    fwd = (d[exit_col] / d["p_11"] - 1) * 100
    return pd.Series(side * fwd - np.abs(side) * cost_pct, index=d.index)


def sharpe(x: pd.Series) -> float:
    return x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan


def backtest(d: pd.DataFrame, cost_pct: float) -> None:
    hr("4. БЭКТЕСТ (доходность в % от номинала позиции)")
    s = strat(d, ENTRY_Z, LOOKBACK, "p_close", cost_pct).dropna()
    split = int(len(s) * 0.6)

    print(f"{'период':>16} {'сделок':>8} {'сумма':>9} {'сред.':>9} "
          f"{'Sharpe':>8} {'winrate':>9} {'просадка':>10}")
    print("-" * 76)
    for name, part in (("вся история", s), ("первые 60%", s.iloc[:split]),
                       ("последние 40%", s.iloc[split:])):
        tr = part[part != 0]
        if tr.empty:
            continue
        eq = part.cumsum()
        print(f"{name:>16} {len(tr):>8} {part.sum():>8.1f}% {tr.mean():>8.3f}% "
              f"{sharpe(part):>8.2f} {(tr > 0).mean() * 100:>8.1f}% "
              f"{(eq.cummax() - eq).max():>9.1f}%")

    rng = np.random.default_rng(20260908)
    active = (s != 0).to_numpy()
    fwd = ((d["p_close"] / d["p_11"] - 1) * 100).reindex(s.index).to_numpy()
    totals = [np.nansum(np.where(active, rng.choice([-1, 1], len(s)) * fwd
                                 - cost_pct, 0)) for _ in range(2000)]
    pct = (np.array(totals) < s.sum()).mean() * 100
    print(f"\nСлучайная сторона: медиана {np.median(totals):+.1f}%, "
          f"95-й перцентиль {np.percentile(totals, 95):+.1f}%")
    print(f"Стратегия обходит {pct:.1f}% случайных вариантов "
          f"({'сигнал есть' if pct > 95 else 'НЕ отличима от случайной'})")


def robustness(d: pd.DataFrame, cost_pct: float) -> None:
    hr("5. УСТОЙЧИВОСТЬ К ПАРАМЕТРАМ")
    rows = []
    for z, lb, ex in itertools.product(
            [0.5, 0.75, 1.0, 1.25, 1.5], [20, 40, 60, 90, 120],
            ["p_14", "p_18", "p_close"]):
        s = strat(d, z, lb, ex, cost_pct).dropna()
        if (s != 0).sum() < 20:
            continue
        rows.append({"порог": z, "окно": lb, "выход": ex,
                     "сумма": s.sum(), "sharpe": sharpe(s)})
    res = pd.DataFrame(rows)

    print(f"{'порог':>7} " + "".join(f"{f'окно {lb}':>13}" for lb in
                                     [20, 40, 60, 90, 120]))
    print("-" * 72)
    for z in [0.5, 0.75, 1.0, 1.25, 1.5]:
        cells = []
        for lb in [20, 40, 60, 90, 120]:
            m = res[(res["порог"] == z) & (res["окно"] == lb)
                    & (res["выход"] == "p_close")]
            cells.append(f"{m['сумма'].iloc[0]:+7.1f}%({m['sharpe'].iloc[0]:.1f})"
                         if len(m) else "  -")
        print(f"{z:>7} " + "".join(f"{c:>13}" for c in cells))

    print(f"\nВсего комбинаций: {len(res)}   прибыльных: "
          f"{(res['сумма'] > 0).sum()} ({(res['сумма'] > 0).mean() * 100:.0f}%)")
    print(f"медианная сумма {res['сумма'].median():+.1f}%, "
          f"медианный Sharpe {res['sharpe'].median():.2f}, "
          f"худшая {res['сумма'].min():+.1f}%")


if __name__ == "__main__":
    asset = (sys.argv[1] if len(sys.argv) > 1 else "COFFEE").upper()
    spec = SPECS[asset]

    hr(f"1. ДАННЫЕ: {asset} ({spec.name})")
    bars = load_m1(asset)
    d = daily_table(bars)
    price = float(d["p_close"].iloc[-1])
    cost_pct = spec.cost_pct(price)
    print(f"минуток: {len(bars):,}   торговых дней: {len(d)}   "
          f"{d['date'].min():%Y-%m-%d} .. {d['date'].max():%Y-%m-%d}")
    print(f"цена {price:.3f}, номинал {spec.notional(price):,.0f} руб, "
          f"издержки на круг {spec.cost_rt(price):.2f} руб = {cost_pct:.3f}%")
    print(f"утренний объём: {d['vol_morning'].sum() / d['vol_day'].sum() * 100:.1f}% "
          f"дневного   ст.откл дрейфа: {d['drift'].std():.2f}%")

    spread_estimate(bars, asset)
    significance(d)
    backtest(d, cost_pct)
    robustness(d, cost_pct)

    PROC.mkdir(parents=True, exist_ok=True)
    d.to_parquet(PROC / f"{asset.lower()}_daily.parquet", index=False)
    print(f"\nсохранено -> {PROC / f'{asset.lower()}_daily.parquet'}")
