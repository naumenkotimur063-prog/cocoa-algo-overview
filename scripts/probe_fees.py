"""Фактическая комиссия по РЕАЛЬНЫМ сделкам со счёта - вместо чтения прайс-листа.

Модель издержек в src/specs.py построена на утверждении, что на срочном рынке
Мосбиржи мейкер биржевой сбор не платит, а тейкер платит 0.01320% от стоимости
контракта. Утверждение взято из тарифов биржи и НЕ проверено на том, что из
этого реально доходит до клиента Финама.

Здесь мы не спорим с прайс-листом, а смотрим отчёт по счёту: сколько рублей
списано за конкретные сделки. Только чтение, ни одной заявки не отправляется.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.finam import FinamClient, FinamError  # noqa: E402


def hr(t: str) -> None:
    print(f"\n{'=' * 76}\n{t}\n{'=' * 76}")


def try_get(c: FinamClient, path: str, params: dict | None = None):
    """Эндпоинты сделок и транзакций в клиенте не заведены - пробуем напрямую,
    потому что имена в API могли меняться."""
    try:
        return c._request("GET", path, params=params)
    except FinamError as e:
        return {"__error__": str(e)[:160]}


if __name__ == "__main__":
    c = FinamClient()                      # allow_trading=False по умолчанию
    acc = c.session_details().get("account_ids", [])
    if not acc:
        sys.exit("Счета не найдены")
    account_id = acc[0]
    print(f"Счёт: {account_id}   (клиент в режиме только чтения)")

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=180)
    iso = lambda d: d.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    win = {"interval.start_time": iso(start), "interval.end_time": iso(end)}

    for name, path in (
        ("СДЕЛКИ", f"/v1/accounts/{account_id}/trades"),
        ("ТРАНЗАКЦИИ", f"/v1/accounts/{account_id}/transactions"),
    ):
        hr(f"{name}: {path}")
        r = try_get(c, path, win)
        if "__error__" in r:
            print("недоступно:", r["__error__"])
            continue
        items = r.get("trades") or r.get("transactions") or []
        print(f"записей: {len(items)}")
        for it in items[:8]:
            print("  ", it)
        if len(items) > 8:
            print(f"   ... ещё {len(items) - 8}")

    # ------------------------------------------------------------------
    hr("СВОДКА ПО ВИДАМ СПИСАНИЙ")
    from collections import defaultdict
    import pandas as pd

    tx = try_get(c, f"/v1/accounts/{account_id}/transactions", win).get("transactions", [])

    def amt(t: dict) -> float:
        ch = t.get("change", {})
        return float(ch.get("units", 0)) + float(ch.get("nanos", 0)) / 1e9

    agg = defaultdict(lambda: [0, 0.0])
    for t in tx:
        k = (t.get("transaction_category", ""), t.get("transaction_name", ""))
        agg[k][0] += 1
        agg[k][1] += amt(t)
    print(f"{'категория':>14} {'название':>44} {'штук':>6} {'сумма, руб':>13}")
    print("-" * 82)
    for (cat, nm), (n, s) in sorted(agg.items(), key=lambda x: x[1][1]):
        print(f"{cat:>14} {nm[:44]:>44} {n:>6} {s:>+12.2f}")

    hr("КОМИССИЯ НА КОНТРАКТ ПО ДНЯМ (только торговые сборы)")
    print("«за плечо» исключаем - это плата за перенос, а не за сделку.\n")
    trades = try_get(c, f"/v1/accounts/{account_id}/trades", win).get("trades", [])
    td = defaultdict(float)
    for t in trades:
        d = t["timestamp"][:10]
        td[d] += abs(float(t["size"]["value"]))

    cd = defaultdict(float)
    for t in tx:
        nm = t.get("transaction_name", "")
        if t.get("transaction_category") != "COMMISSION" or "плеч" in nm:
            continue
        cd[t["timestamp"][:10]] += amt(t)

    rows = []
    for d in sorted(set(td) | set(cd)):
        n, fee = td.get(d, 0.0), -cd.get(d, 0.0)
        rows.append({"дата": d, "контрактов": n, "комиссия": fee,
                     "на контракт": fee / n if n else float("nan")})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    tot = df[df["контрактов"] > 0]
    if len(tot):
        print(f"\nИТОГО: {tot['контрактов'].sum():,.0f} контрактов, "
              f"{tot['комиссия'].sum():,.2f} руб  ->  "
              f"{tot['комиссия'].sum() / tot['контрактов'].sum():.3f} руб/контракт")
