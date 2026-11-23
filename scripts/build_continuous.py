"""Шаг 2а: склейка контрактов в непрерывный минутный ряд.

На каждый торговый день берём самый ликвидный контракт (это и есть ближний,
"фронтальный"). Переход между контрактами помечаем флагом is_roll, чтобы
на нём никогда не считать доходность - иначе скачок базиса между контрактами
попадёт в статистику как реальное движение цены и всё исказит.

Результат: data/processed/cocoa_m1.parquet
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.continuous import causal_front_bars
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"


def load_all() -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in sorted(RAW.glob("CC*_m1.parquet"))]
    df = pd.concat(frames, ignore_index=True)
    df["date"] = df["begin"].dt.normalize()
    return df


def pick_front(df: pd.DataFrame) -> pd.DataFrame:
    """Фронтальный контракт на каждый день = максимум дневного оборота."""
    return causal_front_bars(df)


def mark_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Доходности считаем только внутри одного контракта и без разрывов."""
    df = df.copy()
    df["is_roll"] = df["secid"] != df["secid"].shift(1)
    df["gap_min"] = df["begin"].diff().dt.total_seconds() / 60

    # ret в рублях на контракт: шаг цены 0.1 руб/кг * 10 кг = 1 руб,
    # значит движение на 0.1 руб/кг = 1 рубль прибыли на контракт
    df["ret_rub"] = df["close"].diff() * 10.0
    df["ret_pct"] = df["close"].pct_change() * 100

    invalid = df["is_roll"] | (df["gap_min"] > 5)
    df.loc[invalid, ["ret_rub", "ret_pct"]] = pd.NA
    return df


if __name__ == "__main__":
    PROC.mkdir(parents=True, exist_ok=True)

    raw = load_all()
    print(f"загружено минуток по всем контрактам: {len(raw):,}")

    cont = mark_returns(pick_front(raw))
    PROC.mkdir(exist_ok=True)
    cont.to_parquet(PROC / "cocoa_m1.parquet", index=False)

    print(f"непрерывный ряд:  {len(cont):,} минуток")
    print(f"период:           {cont['begin'].min():%Y-%m-%d} .. {cont['begin'].max():%Y-%m-%d}")
    print(f"торговых дней:    {cont['date'].nunique()}")
    print(f"роллов:           {int(cont['is_roll'].sum()) - 1}")
    print(f"\nсохранено -> {PROC / 'cocoa_m1.parquet'}")

    print("\nсколько дней был фронтальным каждый контракт:")
    for secid, n in cont.groupby("secid")["date"].nunique().items():
        print(f"  {secid}: {n:>4}")
