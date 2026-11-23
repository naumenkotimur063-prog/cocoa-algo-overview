"""Запаздывает ли какао на Мосбирже за какао на ICE.

Цена на Мосбирже = ICE x USDRUB. Курс - малая нога: его отклонение 0.10% за
бар против 0.36% у какао, и он дал запаздывание на грани окупаемости
(+0.087% при издержках 0.085%). ICE - главная нога, она двигает цену почти
целиком, поэтому запаздывание за ней должно быть заметно больше.

Проверять это стало возможно только сейчас: у токена есть права IFUS
с нулевой задержкой, и Финам отдаёт минутные свечи по CC@IFUS на 540 дней назад.

Считаем на 5-минутках: минутные движения какао (3 руб) заведомо меньше
издержек (4.32 руб), торговать на них нельзя в принципе.

Окно теста - когда ОБА рынка торгуются: 11:45-20:30 МСК летом.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.finam import FinamClient  # noqa: E402

CACHE = ROOT / "data" / "cache"
MSK = timezone(timedelta(hours=3))
DAYS = 180
COST_PCT = 0.085          # круг по какао на Мосбирже, % от номинала


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def download_ice(days: int = DAYS) -> pd.DataFrame:
    """5-минутки ICE Cocoa. Кэшируются - повторный запуск мгновенный."""
    f = CACHE / f"ice_cc_m5_{days}d.parquet"
    if f.exists():
        return pd.read_parquet(f)

    c = FinamClient()
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    end = datetime.now(timezone.utc)
    cursor = end - timedelta(days=days)
    rows = []
    while cursor < end:
        stop = min(cursor + timedelta(days=20), end)
        rows.extend(c.bars("CC@IFUS", "TIME_FRAME_M5",
                           cursor.strftime(fmt), stop.strftime(fmt)).get("bars", []))
        print(f"  {cursor:%Y-%m-%d} .. {stop:%Y-%m-%d}: всего {len(rows):,} баров")
        cursor = stop

    df = pd.DataFrame({
        "ts": [datetime.fromisoformat(b["timestamp"].replace("Z", "+00:00"))
               .astimezone(MSK).replace(tzinfo=None) for b in rows],
        "ice": [float(b["close"]["value"]) for b in rows],
    }).drop_duplicates(subset=["ts"]).sort_values("ts").reset_index(drop=True)

    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(f, index=False)
    return df


def load_moex() -> pd.DataFrame:
    bars = pd.read_parquet(CACHE / "COCOA_m1_front.parquet")
    s = bars.set_index("begin")["close"].resample("5min").last().dropna()
    return s.reset_index().rename(columns={"begin": "ts", "close": "moex"})


def tstat(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    s = pd.concat([x, y], axis=1).dropna()
    if len(s) < 50:
        return np.nan, np.nan, len(s)
    c = s.iloc[:, 0].corr(s.iloc[:, 1])
    return c, c * np.sqrt((len(s) - 2) / max(1e-12, 1 - c**2)), len(s)


if __name__ == "__main__":
    hr("1. ДАННЫЕ")
    ice = download_ice()
    moex = load_moex()
    m = ice.merge(moex, on="ts", how="inner").sort_values("ts")

    m["gap"] = m["ts"].diff().dt.total_seconds() / 60
    m["r_ice"] = m["ice"].pct_change() * 100
    m["r_moex"] = m["moex"].pct_change() * 100
    m.loc[m["gap"] > 10, ["r_ice", "r_moex"]] = np.nan   # разрыв - приращение недействительно
    m = m.dropna(subset=["r_ice", "r_moex"]).reset_index(drop=True)

    print(f"совпавших 5-минуток: {len(m):,}")
    print(f"период: {m['ts'].min():%Y-%m-%d} .. {m['ts'].max():%Y-%m-%d}")
    print(f"часы совпадения: {m['ts'].dt.hour.min()}:00 .. {m['ts'].dt.hour.max()}:00 МСК")
    print(f"ст.откл за бар: ICE {m['r_ice'].std():.3f}%, Мосбиржа {m['r_moex'].std():.3f}%")

    hr("2. ОДНОВРЕМЕННАЯ СВЯЗЬ")
    c, t, n = tstat(m["r_ice"], m["r_moex"])
    print(f"corr(ICE[t], Мосбиржа[t]) = {c:+.4f}   t = {t:+.1f}")
    print("Для сравнения: у курса доллара та же величина была +0.129.")

    hr("3. ЗАПАЗДЫВАНИЕ")
    print(f"{'сдвиг':>28} {'corr':>9} {'t':>8}  вывод")
    print("-" * 62)
    for lag in (1, 2, 3, 4, 6, 12):
        c, t, _ = tstat(m["r_ice"], m["r_moex"].shift(-lag))
        print(f"ICE[t] -> Мосбиржа[t+{lag}] ({lag * 5:>3} мин) {c:>+9.4f} {t:>+8.2f}"
              f"  {'ЕСТЬ' if abs(t) > 2 else 'нет'}")

    print("\nОбратная проверка - не Мосбиржа ли ведёт ICE:")
    for lag in (1, 2):
        c, t, _ = tstat(m["r_moex"], m["r_ice"].shift(-lag))
        print(f"   Мосбиржа[t] -> ICE[t+{lag}]: corr {c:+.4f}, t {t:+.2f}")

    hr("4. КОНТРОЛЬ НА СОБСТВЕННУЮ ДИНАМИКУ")
    d = pd.DataFrame({"ice": m["r_ice"], "prev": m["r_moex"],
                      "next": m["r_moex"].shift(-1)}).dropna()
    y = d["next"].to_numpy()
    for label, cols in (("только ICE        ", ["ice"]),
                        ("только своё движ. ", ["prev"]),
                        ("оба вместе        ", ["ice", "prev"])):
        X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in cols])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ b
        se = np.sqrt(np.diag(r @ r / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
        parts = "  ".join(f"{c}: коэф={b[i + 1]:+.3f} t={b[i + 1] / se[i + 1]:+.2f}"
                          for i, c in enumerate(cols))
        print(f"  {label} {parts}   R^2={1 - r.var() / y.var():.4f}")

    hr("5. ВЫЖИВАЕТ ЛИ ПОСЛЕ ИЗДЕРЖЕК")
    print(f"Входим в какао в сторону движения ICE, держим N баров. "
          f"Издержки {COST_PCT}% на круг.\n")
    print(f"{'порог':>8} {'удерж.':>9} {'сделок':>9} {'заработок':>12} "
          f"{'после издержек':>16} {'итого':>10}")
    print("-" * 70)
    sd = m["r_ice"].std()
    for k in (1, 2, 3, 4):
        sig = np.sign(m["r_ice"]) * (m["r_ice"].abs() > k * sd)
        for hold in (1, 2, 3, 6):
            fwd = (m["moex"].shift(-hold) / m["moex"] - 1) * 100
            pnl = (sig * fwd).dropna()
            act = pnl[sig.reindex(pnl.index) != 0]
            if len(act) < 40:
                continue
            g = act.mean()
            print(f"{k:>6}σ {hold * 5:>7} м {len(act):>9,} {g:>+11.4f}% "
                  f"{g - COST_PCT:>+15.4f}% {(g - COST_PCT) * len(act):>+9.0f}%")
