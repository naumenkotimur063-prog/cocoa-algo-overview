"""Шаг 4г: проверка сигнала на прочность.

Результат из analyze_basis.py выглядит слишком хорошо, поэтому проверяем его
на три главные ловушки, на которых ломается большинство бэктестов:

  1. ПЕРЕКРЫТИЕ ОКОН. Доходности за 10 дней, посчитанные каждый день, перекрываются
     на 9/10. Наблюдения не независимы, и t-статистика завышена примерно в
     sqrt(10) раз. Считаем заново по НЕперекрывающимся окнам и через
     поправку Ньюи-Уэста.

  2. ЭТО ПРОСТО ОТКАТ ПОСЛЕ ДВИЖЕНИЯ? Может быть, базис ни при чём, а какао
     само по себе откатывает после резких движений. Проверяем: остаётся ли
     сигнал значимым, если добавить в модель прошлую доходность самой Мосбиржи.

  3. СДВИГ ДАТ. Если ряды ICE и Мосбиржи разъехались на день, ошибка измерения
     сама создаст ложный возврат к среднему. Сверяем выравнивание.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def newey_west_t(x: np.ndarray, y: np.ndarray, lags: int) -> tuple[float, float]:
    """Наклон регрессии y на x и его t-статистика с поправкой на автокорреляцию."""
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    xtx_inv = np.linalg.inv(X.T @ X)

    S = (X * resid[:, None]).T @ (X * resid[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        u = X * resid[:, None]
        G = u[L:].T @ u[:-L]
        S += w * (G + G.T)

    cov = xtx_inv @ S @ xtx_inv
    return beta[1], beta[1] / np.sqrt(cov[1, 1])


def check_alignment(df: pd.DataFrame) -> None:
    hr("3. СВЕРКА ВЫРАВНИВАНИЯ РЯДОВ (сдвиг дат создал бы ложный сигнал)")
    d = df.copy()
    d["r_moex"] = d["moex"].pct_change()
    d["r_fair"] = d["fair"].pct_change()
    print("Корреляция дневных доходностей Мосбиржи и справедливой цены:")
    for sh in (-2, -1, 0, 1, 2):
        c = d["r_moex"].corr(d["r_fair"].shift(sh))
        mark = "  <-- максимум" if sh == 0 else ""
        print(f"    сдвиг справедливой цены на {sh:+d} дн: {c:+.3f}{mark}")
    print("\n  Если максимум корреляции на сдвиге 0 - ряды выровнены верно.")


def nonoverlapping(df: pd.DataFrame) -> None:
    hr("1. ЧЕСТНАЯ ЗНАЧИМОСТЬ: НЕПЕРЕКРЫВАЮЩИЕСЯ ОКНА И ПОПРАВКА НЬЮИ-УЭСТА")
    d = df.dropna(subset=["resid"]).reset_index(drop=True)

    print(f"{'гориз.':>8} {'наблюдений':>12} {'corr':>8} {'наивная t':>11} "
          f"{'t Ньюи-Уэста':>14} {'t по неперекр.':>16}")
    print("-" * 74)

    for n in (1, 3, 5, 10):
        d[f"fwd{n}"] = d["moex"].shift(-n) / d["moex"] - 1
        sub = d[["resid", f"fwd{n}"]].dropna()
        x, y = sub["resid"].to_numpy(), sub[f"fwd{n}"].to_numpy()

        c = np.corrcoef(x, y)[0, 1]
        t_naive = c * np.sqrt((len(x) - 2) / max(1e-12, 1 - c**2))
        _, t_nw = newey_west_t(x, y, lags=n)

        # неперекрывающиеся: берём каждое n-е наблюдение
        xs, ys = x[::n], y[::n]
        cn = np.corrcoef(xs, ys)[0, 1]
        t_no = cn * np.sqrt((len(xs) - 2) / max(1e-12, 1 - cn**2))

        print(f"{n:>6} дн {len(x):>12} {c:>+8.3f} {t_naive:>+11.2f} "
              f"{t_nw:>+14.2f} {t_no:>+11.2f} (n={len(xs)})")

    print("\n  Порог значимости |t| > 2. Наивная t завышена из-за перекрытия окон.")


def control_for_momentum(df: pd.DataFrame) -> None:
    hr("2. КОНТРОЛЬ: ЭТО НЕ ПРОСТО ОТКАТ ПОСЛЕ ДВИЖЕНИЯ?")
    d = df.dropna(subset=["resid"]).reset_index(drop=True)
    d["past5"] = d["moex"].pct_change(5)
    d["fwd5"] = d["moex"].shift(-5) / d["moex"] - 1
    sub = d[["resid", "past5", "fwd5"]].dropna()

    print(f"Корреляция отклонения базиса с прошлой доходностью: "
          f"{sub['resid'].corr(sub['past5']):+.3f}")
    print("(если она близка к 1, базис - это просто переименованное движение цены)\n")

    y = sub["fwd5"].to_numpy()
    for label, cols in [
        ("только базис          ", ["resid"]),
        ("только прошлое движ.  ", ["past5"]),
        ("оба вместе            ", ["resid", "past5"]),
    ]:
        X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy() for c in cols])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        s2 = resid @ resid / (len(y) - X.shape[1])
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        parts = "  ".join(
            f"{c}: b={beta[i+1]:+.4f} t={beta[i+1]/se[i+1]:+.2f}"
            for i, c in enumerate(cols)
        )
        r2 = 1 - resid.var() / y.var()
        print(f"  {label} {parts}   R^2={r2:.3f}")

    print("\n  Если у 'resid' в последней строке |t| падает ниже 2 - сигнал")
    print("  объясняется обычным откатом, и отдельной ценности в базисе нет.")


if __name__ == "__main__":
    df = pd.read_parquet(PROC / "basis_daily.parquet")
    print(f"Данные: {len(df)} дней, {df['date'].min():%Y-%m-%d} .. "
          f"{df['date'].max():%Y-%m-%d}")
    check_alignment(df)
    nonoverlapping(df)
    control_for_momentum(df)
