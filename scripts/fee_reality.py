"""Фактическая комиссия на контракт по реальным сделкам счёта.

Зачем: модель издержек в src/specs.py собрана из тарифов (Финам 0.45 руб +
биржевой сбор 0.01320% для тейкера, 0 для мейкера). Ни одна из этих цифр не
проверялась на том, что реально списывается со счёта.

Как меряем. Комиссия в отчёте приходит одной строкой на весь счёт и с
задержкой в день-два, поэтому делить подневно нельзя - получаются дни с
нулём при живых сделках. Зато СУММА за период от задержки не зависит:
берём окно, где торговались только фьючерсы (без биржевых фондов, у них
своя тарифная сетка), и делим весь сбор на все контракты.

ВАЖНОЕ ОГРАНИЧЕНИЕ. Все сделки в выборке - ручные, по рынку. Поэтому замер
говорит только о цене ТЕЙКЕРА. Дешевле ли мейкер, эти данные сказать не могут:
пассивных исполнений в истории счёта просто нет.

Только чтение. Ни одной заявки не отправляется.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.finam import FinamClient  # noqa: E402
from src.specs import SPECS, TAKER_RATE  # noqa: E402

# Тариф по документации - то, с чем сравниваем замер.
BROKER_FEE_DOC = 0.45

FORTS = "@RTSX"


def hr(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def amount(t: dict) -> float:
    ch = t.get("change", {})
    return float(ch.get("units", 0)) + float(ch.get("nanos", 0)) / 1e9


if __name__ == "__main__":
    c = FinamClient()
    aid = c.session_details()["account_ids"][0]
    end = datetime.now(timezone.utc)
    win = {"interval.start_time": (end - timedelta(days=180)).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "interval.end_time": end.strftime("%Y-%m-%dT%H:%M:%SZ")}

    trades = c._request("GET", f"/v1/accounts/{aid}/trades", params=win)["trades"]
    tx = c._request("GET", f"/v1/accounts/{aid}/transactions", params=win)["transactions"]

    tr = pd.DataFrame([{"day": t["timestamp"][:10], "symbol": t["symbol"],
                        "size": abs(float(t["size"]["value"])),
                        "price": float(t["price"]["value"])} for t in trades])
    tr["forts"] = tr["symbol"].str.endswith(FORTS)

    fee = defaultdict(float)
    for t in tx:
        nm = t.get("transaction_name", "")
        if t.get("transaction_category") == "COMMISSION" and "плеч" not in nm:
            fee[t["timestamp"][:10]] += -amount(t)

    # окно без биржевых фондов: с первого дня, после которого их больше нет
    fund_days = sorted(tr.loc[~tr["forts"], "day"].unique())
    start = (pd.Timestamp(fund_days[-1]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d") \
        if fund_days else tr["day"].min()
    hr(f"ЧИСТОЕ ОКНО: только фьючерсы, с {start}")

    sub = tr[tr["day"] >= start]
    print(sub.groupby("symbol").agg(сделок=("size", "size"),
                                    контрактов=("size", "sum"),
                                    дней=("day", "nunique"))
          .sort_values("контрактов", ascending=False).to_string())

    n = sub["size"].sum()
    f = sum(v for k, v in fee.items() if k >= start)
    print(f"\nконтрактов {n:,.0f}   комиссия {f:,.2f} руб   ->  "
          f"{f / n:.3f} руб/контракт (все фьючерсы)")

    hr("ТОЛЬКО КАКАО: дни, где ничего кроме какао не торговалось")
    cocoa_days = [d for d, g in sub.groupby("day")
                  if set(g["symbol"]) <= {"CCQ6@RTSX", "CCX6@RTSX"}]
    cs = sub[sub["day"].isin(cocoa_days)]
    cn = cs["size"].sum()
    cf = sum(v for k, v in fee.items() if k in cocoa_days)
    px = float((cs["price"] * cs["size"]).sum() / cn)
    model_taker = BROKER_FEE_DOC + SPECS["COCOA"].notional(px) * TAKER_RATE
    print(f"дней {len(cocoa_days)}   контрактов {cn:,.0f}   "
          f"средняя цена {px:.1f}   комиссия {cf:,.2f} руб")
    print(f"\n{'ФАКТ (тейкер)':>26}: {cf / cn:.3f} руб/контракт за сторону")
    print(f"{'модель, тейкер':>26}: {model_taker:.3f}")
    print(f"{'модель, мейкер':>26}: {BROKER_FEE_DOC:.3f}")
    print(f"{'факт / модель':>26}: {cf / cn / model_taker:.2f}x")

    hr("ЧТО ЭТО ЗНАЧИТ")
    print("Модель тейкера занижена примерно вдвое: реальная цена агрессивной")
    print("сделки около {:.1f} руб за сторону, а не {:.1f}.".format(cf / cn, model_taker))
    print("Про мейкера данные молчат - пассивных исполнений в истории нет.")
    print("Ответить может только живой тест с одной настоящей лимитной заявкой.")
