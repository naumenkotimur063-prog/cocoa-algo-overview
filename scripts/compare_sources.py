"""Можно ли перевести систему на данные Финама вместо ISS.

Аргументы за Финам: торгуем именно там, исполнение пойдёт по его ценам,
и он устоял 10.09.2026, когда Мосбиржа была недоступна.

Но вся история у нас из ISS. Если сегодняшний дрейф считать по Финаму, а норму
за 60 дней - по ISS, то z окажется смещённым. Внутри одного ряда источники
смешивать нельзя, поэтому переход возможен только целиком.

Отвечаем на три вопроса фактами:
  1. на какую глубину Финам вообще отдаёт минутные свечи (хватит ли на историю),
  2. насколько расходятся дрейф и z по дням,
  3. как часто из-за расхождения меняется ТОРГОВОЕ РЕШЕНИЕ - только это
     в конечном счёте и важно.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import iss, marketdata as md, strategy  # noqa: E402

LOOKBACK, ENTRY_Z, ICE_H = strategy.LOOKBACK, strategy.ENTRY_Z, strategy.ICE_OPEN_HOUR


def hr(t: str) -> None:
    print(f"\n{'=' * 74}\n{t}\n{'=' * 74}")


def daily_from(bars: pd.DataFrame) -> pd.DataFrame:
    mins = bars["begin"].dt.hour * 60 + bars["begin"].dt.minute
    bars = bars.assign(d=bars["begin"].dt.date)
    g = bars[mins <= ICE_H * 60].groupby("d")
    out = pd.DataFrame({"p_open": g["close"].first(), "p_11": g["close"].last()})
    out["drift"] = (out["p_11"] / out["p_open"] - 1) * 100
    return out


def zscore(drift: pd.Series) -> pd.Series:
    past = drift.shift(1)
    return (drift - past.rolling(LOOKBACK, min_periods=20).mean()) \
        / past.rolling(LOOKBACK, min_periods=20).std()


def side(z: pd.Series) -> pd.Series:
    return pd.Series(np.where(z > ENTRY_Z, -1, np.where(z < -ENTRY_Z, 1, 0)),
                     index=z.index)


def probe_depth(secid: str) -> None:
    """На сколько дней назад Финам отдаёт минутки."""
    for days in (7, 30, 90, 180, 365):
        start = date.today() - timedelta(days=days)
        try:
            b = md.finam_candles(secid, str(start), str(start + timedelta(days=3)), 1)
            got = f"{len(b)} баров, первый {b['begin'].min():%Y-%m-%d}" if not b.empty \
                else "пусто"
        except Exception as e:                       # noqa: BLE001
            got = f"ошибка {type(e).__name__}"
        print(f"    {days:>4} дней назад ({start}): {got}")


if __name__ == "__main__":
    days = int(sys.argv[1]) if len(sys.argv) > 1 else 45
    start = date.today() - timedelta(days=days)
    end = date.today()

    hr("1. ГЛУБИНА МИНУТНЫХ ДАННЫХ У ФИНАМА")
    print("  CCX6:")
    probe_depth("CCX6")

    hr(f"2. РАСХОЖДЕНИЕ ИСТОЧНИКОВ ЗА ПОСЛЕДНИЕ {days} ДНЕЙ")
    for asset in strategy.TRADED:
        secid = iss.live_contracts(asset)["SECID"].iloc[0]
        # берём фронтальный на сегодня; для короткого окна этого достаточно
        live = iss.live_contracts(asset)["SECID"].tolist()
        vols = {s: iss.candles(s, str(end - timedelta(days=5)), str(end),
                               iss.D1)["volume"].sum() for s in live}
        secid = max(vols, key=vols.get)

        a = daily_from(iss.candles(secid, str(start), str(end), iss.M1))
        b = daily_from(md.finam_candles(secid, str(start), str(end), 1))
        m = a.join(b, lsuffix="_iss", rsuffix="_fin", how="inner").dropna()
        if m.empty:
            print(f"{asset}: нет пересечения дней")
            continue

        m["z_iss"], m["z_fin"] = zscore(m["drift_iss"]), zscore(m["drift_fin"])
        m["s_iss"], m["s_fin"] = side(m["z_iss"]), side(m["z_fin"])
        ok = m.dropna(subset=["z_iss", "z_fin"])

        print(f"\n{asset} ({secid}), совпавших дней: {len(m)}")
        print(f"  первая сделка: расходится в {(m['p_open_iss'] != m['p_open_fin']).sum()} днях, "
              f"макс. {abs(m['p_open_iss'] - m['p_open_fin']).max():.4f}")
        print(f"  цена 11:00:    расходится в {(m['p_11_iss'] != m['p_11_fin']).sum()} днях, "
              f"макс. {abs(m['p_11_iss'] - m['p_11_fin']).max():.4f}")
        print(f"  дрейф:         сред. |разница| {abs(m['drift_iss'] - m['drift_fin']).mean():.4f} п.п., "
              f"макс. {abs(m['drift_iss'] - m['drift_fin']).max():.4f}")
        if not ok.empty:
            dz = abs(ok["z_iss"] - ok["z_fin"])
            diff = (ok["s_iss"] != ok["s_fin"]).sum()
            print(f"  z-оценка:      сред. |разница| {dz.mean():.4f}, макс. {dz.max():.4f}")
            print(f"  РЕШЕНИЯ:       различаются в {diff} днях из {len(ok)} "
                  f"({diff / len(ok) * 100:.1f}%)")
            if diff:
                bad = ok[ok["s_iss"] != ok["s_fin"]]
                for d, r in bad.head(5).iterrows():
                    print(f"      {d}: ISS z={r['z_iss']:+.2f}->{int(r['s_iss']):+d}, "
                          f"Финам z={r['z_fin']:+.2f}->{int(r['s_fin']):+d}")

    hr("ВЫВОД")
    print("Если решения совпадают почти всегда - переход безопасен, но делать его")
    print("надо целиком: пересчитать всю историю по Финаму, иначе норма и текущий")
    print("день окажутся из разных источников.")
    print("Если решения расходятся заметно - переходить нельзя без пересчёта")
    print("бэктеста на данных Финама, потому что все наши цифры получены на ISS.")
