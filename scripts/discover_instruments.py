"""Что вообще торгуется на срочном рынке и что из этого нам подходит.

Ищем инструменты, похожие на какао по устройству: рублёвый расчётный фьючерс
на ЗАРУБЕЖНЫЙ актив, чья домашняя биржа открывается позже Мосбиржи. Именно
в этом разрыве живёт наш сигнал.

Заодно нужна контрольная группа - инструменты БЕЗ слепого окна (круглосуточные
или на российском активе). Если эффект найдётся и там, наше объяснение неверно.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import iss  # noqa: E402


def all_futures() -> pd.DataFrame:
    payload = iss._get(
        f"{iss.FORTS}/securities.json",
        {"iss.meta": "off",
         "securities.columns": "SECID,SHORTNAME,SECNAME,ASSETCODE,LASTTRADEDATE"},
    )
    sec = payload["securities"]
    return pd.DataFrame(sec["data"], columns=sec["columns"])


def with_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Дневной оборот по каждому инструменту - нужен, чтобы отсеять неликвид."""
    payload = iss._get(
        f"{iss.FORTS}/securities.json",
        {"iss.meta": "off", "iss.only": "marketdata",
         "marketdata.columns": "SECID,VALTODAY,VOLTODAY,NUMTRADES"},
    )
    md = payload["marketdata"]
    m = pd.DataFrame(md["data"], columns=md["columns"])
    return df.merge(m, on="SECID", how="left")


if __name__ == "__main__":
    df = with_volume(all_futures())
    for c in ("VALTODAY", "VOLTODAY", "NUMTRADES"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    print(f"Всего фьючерсов на срочном рынке: {len(df)}")
    print(f"Уникальных базовых активов:       {df['ASSETCODE'].nunique()}\n")

    # агрегируем по базовому активу: нас интересует инструмент, а не отдельный контракт
    g = (df.groupby("ASSETCODE")
         .agg(контрактов=("SECID", "size"),
              оборот=("VALTODAY", "sum"),
              сделок=("NUMTRADES", "sum"),
              название=("SECNAME", "first"))
         .sort_values("оборот", ascending=False))

    liquid = g[g["оборот"] > 50_000_000]
    print(f"Базовых активов с оборотом свыше 50 млн руб/день: {len(liquid)}\n")
    print(f"{'код':>10} {'оборот, млн':>13} {'сделок':>9}  название")
    print("-" * 78)
    for code, r in liquid.iterrows():
        print(f"{code:>10} {r['оборот'] / 1e6:>13,.0f} {int(r['сделок']):>9}  "
              f"{r['название'][:44]}")

    print("\n" + "=" * 78)
    print("ТОВАРНЫЕ И ЗАРУБЕЖНЫЕ - кандидаты в основную группу")
    print("=" * 78)
    pattern = ("какао|кофе|сахар|сок|пшениц|хлопок|соя|кукуруз|"
               "золот|серебр|платин|палладий|нефт|газ|медь|алюмин|никел")
    cand = g[g["название"].str.contains(pattern, case=False, na=False)]
    for code, r in cand.iterrows():
        mark = "ликвиден" if r["оборот"] > 50_000_000 else "мало оборота"
        print(f"{code:>10} {r['оборот'] / 1e6:>10,.0f} млн  {mark:>13}  "
              f"{r['название'][:40]}")
