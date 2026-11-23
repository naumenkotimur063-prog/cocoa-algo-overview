"""Шаг 1: качаем всю доступную историю фьючерсов на какао с MOEX ISS.

Фьючерс на какао запущен 24.09.2024, за это время сменилось несколько
контрактов. Расписание исполнения менялось (было март/май/июль/сентябрь/декабрь,
с 2026 стало февраль/апрель/июнь/август/ноябрь), поэтому коды не угадываем,
а перебираем все 12 месяцев и оставляем те, по которым ISS реально отдал данные.

Результат: data/raw/<SECID>_m1.parquet  (минутки, по контрактам)
           data/raw/<SECID>_d1.parquet  (дневки, по контрактам)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import iss  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# Буквенные коды месяцев поставки на срочном рынке
MONTH_CODES = "FGHJKMNQUVXZ"
YEARS = {"4": 2024, "5": 2025, "6": 2026, "7": 2027}

START, END = "2024-09-01", "2027-12-31"


def discover() -> list[str]:
    """Перебираем CC<месяц><год> и оставляем коды с реальными сделками."""
    found = []
    for year_digit in YEARS:
        for m in MONTH_CODES:
            secid = f"CC{m}{year_digit}"
            d1 = iss.candles(secid, START, END, iss.D1)
            if d1.empty:
                continue
            found.append(secid)
            d1.to_parquet(RAW / f"{secid}_d1.parquet", index=False)
            print(
                f"  {secid}: {len(d1):>4} дней  "
                f"{d1['begin'].min():%Y-%m-%d} .. {d1['begin'].max():%Y-%m-%d}"
            )
    return found


def download_minutes(secids: list[str]) -> None:
    for secid in secids:
        out = RAW / f"{secid}_m1.parquet"
        if out.exists():
            print(f"  {secid}: уже скачан, пропускаю")
            continue
        m1 = iss.candles(secid, START, END, iss.M1)
        m1.to_parquet(out, index=False)
        days = m1["begin"].dt.date.nunique() if not m1.empty else 0
        print(f"  {secid}: {len(m1):>7} минуток за {days} дней -> {out.name}")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)

    print("Ищу контракты на какао (перебор кодов)...")
    secids = discover()
    if not secids:
        raise SystemExit("Ни одного контракта не найдено - проверь доступ к iss.moex.com")

    print(f"\nНайдено контрактов: {len(secids)} -> {', '.join(secids)}")
    print("\nКачаю минутные свечи (это дольше всего)...")
    download_minutes(secids)

    print("\nГотово.")
