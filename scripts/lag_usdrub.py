"""Запаздывает ли какао за курсом доллара.

Цена какао на Мосбирже = ICE (USD) x USDRUB. Значит движение курса ОБЯЗАНО
переоценить какао, и это не прогноз, а тождество. Вопрос лишь в скорости:
если рынок отыгрывает курс мгновенно, торговать нечего; если с задержкой
в десяток минут - это сигнал, срабатывающий много раз за день.

Почему задержка правдоподобна: Si торгуется на 186 млрд руб в день против
2.4 млрд у какао, и 88% открытого интереса в какао - физлица. Крупный
ликвидный инструмент вполне может вести за собой мелкий розничный.

Проверяем:
  1. одновременную связь - насколько они вообще ходят вместе,
  2. запаздывание - предсказывает ли движение Si следующий бар какао,
  3. остаётся ли сигнал после контроля на собственную динамику какао,
  4. переживает ли он издержки.

Данные: 10-минутки, потому что и торговать пришлось бы на таком горизонте -
минутные движения какао (3 руб) меньше издержек (4.32 руб) по построению.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.specs import SPECS  # noqa: E402

RAW, CACHE = ROOT / "data" / "raw", ROOT / "data" / "cache"
COST_PCT = 0.085          # круг по какао в % от номинала
MAX_GAP_MIN = 15          # больше - значит был перерыв, приращение не считаем


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def load_aligned() -> pd.DataFrame:
    si = pd.read_parquet(RAW / "si_m10.parquet")[["begin", "usdrub"]]

    cocoa = pd.read_parquet(CACHE / "COCOA_m1_front.parquet")
    # минутки какао сводим к 10-минутной сетке Si, беря последнюю цену в бакете
    cocoa = cocoa.set_index("begin")["close"].resample("10min").last().dropna()
    cocoa = cocoa.reset_index().rename(columns={"close": "cocoa"})

    m = si.merge(cocoa, on="begin", how="inner").sort_values("begin")
    m["gap"] = m["begin"].diff().dt.total_seconds() / 60
    m["r_si"] = m["usdrub"].pct_change() * 100
    m["r_cc"] = m["cocoa"].pct_change() * 100

    # приращения через перерыв (ночь, клиринг, выходные) недействительны
    bad = m["gap"] > MAX_GAP_MIN
    m.loc[bad, ["r_si", "r_cc"]] = np.nan
    return m.dropna(subset=["r_si", "r_cc"]).reset_index(drop=True)


def tstat(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    s = pd.concat([x, y], axis=1).dropna()
    c = s.iloc[:, 0].corr(s.iloc[:, 1])
    return c, c * np.sqrt((len(s) - 2) / max(1e-12, 1 - c**2)), len(s)


if __name__ == "__main__":
    m = load_aligned()
    hr("1. ДАННЫЕ")
    print(f"10-минутных баров с обоими инструментами: {len(m):,}")
    print(f"период: {m['begin'].min():%Y-%m-%d} .. {m['begin'].max():%Y-%m-%d}")
    print(f"ст.откл за бар: Si {m['r_si'].std():.3f}%, какао {m['r_cc'].std():.3f}%")

    hr("2. ОДНОВРЕМЕННАЯ СВЯЗЬ (отыгрывается ли курс сразу)")
    c, t, n = tstat(m["r_si"], m["r_cc"])
    print(f"corr(Si[t], какао[t]) = {c:+.4f}   t = {t:+.1f}")
    print("Если связь сильная - курс отыгрывается внутри того же бара,")
    print("и торговать нечего. Если слабая - либо запаздывает, либо какао")
    print("двигают в основном новости по самому какао, а не курс.")

    hr("3. ЗАПАЗДЫВАНИЕ: предсказывает ли Si следующие бары какао")
    print(f"{'сдвиг':>22} {'corr':>9} {'t':>8} {'наблюдений':>12}  вывод")
    print("-" * 74)
    for lag in (1, 2, 3, 6):
        c, t, n = tstat(m["r_si"], m["r_cc"].shift(-lag))
        v = "ЕСТЬ" if abs(t) > 2 else "нет"
        print(f"Si[t] -> какао[t+{lag}] ({lag * 10:>3} мин) {c:>+9.4f} {t:>+8.2f} "
              f"{n:>12,}  {v}")

    print("\nОбратная проверка - не какао ли ведёт за собой Si:")
    for lag in (1, 2):
        c, t, n = tstat(m["r_cc"], m["r_si"].shift(-lag))
        print(f"   какао[t] -> Si[t+{lag}]: corr {c:+.4f}, t {t:+.2f}")

    hr("4. КОНТРОЛЬ НА СОБСТВЕННУЮ ДИНАМИКУ КАКАО")
    d = pd.DataFrame({
        "si": m["r_si"], "cc_prev": m["r_cc"], "cc_next": m["r_cc"].shift(-1),
    }).dropna()
    y = d["cc_next"].to_numpy()
    for label, cols in (("только Si          ", ["si"]),
                        ("только своё движение", ["cc_prev"]),
                        ("оба вместе         ", ["si", "cc_prev"])):
        X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in cols])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ b
        se = np.sqrt(np.diag(r @ r / (len(y) - X.shape[1]) * np.linalg.inv(X.T @ X)))
        parts = "  ".join(f"{c}: коэф={b[i + 1]:+.3f} t={b[i + 1] / se[i + 1]:+.2f}"
                          for i, c in enumerate(cols))
        print(f"  {label} {parts}   R^2={1 - r.var() / y.var():.4f}")

    hr("5. ВЫЖИВАЕТ ЛИ ПОСЛЕ ИЗДЕРЖЕК")
    print(f"Правило: если |движение Si| выше порога, входим в какао в ту же")
    print(f"сторону на один бар. Издержки {COST_PCT}% на круг.\n")
    print(f"{'порог по Si':>14} {'сделок':>9} {'% баров':>9} {'до издержек':>13} "
          f"{'после':>10} {'средняя':>10}")
    print("-" * 70)
    for k in (0.5, 1.0, 1.5, 2.0, 3.0):
        thr = k * m["r_si"].std()
        sig = np.sign(m["r_si"]) * (m["r_si"].abs() > thr)
        pnl = (sig * m["r_cc"].shift(-1)).dropna()
        act = pnl[sig.reindex(pnl.index) != 0]
        if len(act) < 30:
            continue
        net = act - COST_PCT
        print(f"{k:>6.1f} ст.откл {len(act):>9,} {len(act) / len(m) * 100:>8.1f}% "
              f"{act.sum():>+12.1f}% {net.sum():>+9.1f}% {net.mean():>+9.4f}%")

    hr("КАК ЧИТАТЬ")
    print("Нужно, чтобы в пункте 3 нашлась значимая связь на сдвиге 1-2 бара,")
    print("в пункте 4 она пережила контроль, а в пункте 5 осталась плюсовой")
    print("ПОСЛЕ издержек. Провал любого пункта закрывает идею.")
