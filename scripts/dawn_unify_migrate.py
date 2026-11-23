"""Пересчёт журнала РАССВЕТА по ТЕКУЩИМ правилам src/strategy.py.

Использован 15.09.2026 дважды: переход на цену 10:59 и порог 0.75.
Каждый запуск с --apply сохраняет копию журнала с отметкой времени.

Исходное назначение - перевод на единое определение цены 11:00.

До 15.09.2026 сигнал брал закрытие бара 11:00 (то есть 11:00:59), и боевой
контур в 11:00:02 видел от этой минуты пару секунд. Решения за прошедшие дни
форвард-теста поэтому посчитаны нестрого. Здесь они пересчитываются по новому
правилу - закрытие бара 10:59:

  - z, дрейф и сторона пересчитываются по барам;
  - цена входа, спред и задержка, ЗАМЕРЕННЫЕ вживую, сохраняются как есть;
  - для восстановленных дней цена входа = закрытие бара 10:59;
  - результат пересчитывается из цен.

Перед записью сохраняется копия data/dawn_journal_before_unify.csv.

    python scripts/dawn_unify_migrate.py          показать, что изменится
    python scripts/dawn_unify_migrate.py --apply  записать
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import strategy  # noqa: E402
from src.specs import SPECS  # noqa: E402

DATA = ROOT / "data"
J = DATA / "dawn_journal.csv"
STATE = DATA / "dawn_state.json"

if __name__ == "__main__":
    apply = "--apply" in sys.argv
    for f in DATA.glob("drift_*.parquet"):      # кэш посчитан по старому правилу
        if apply:
            f.unlink()
        print(f"кэш {f.name}: {'удалён' if apply else 'будет удалён'}")

    df = pd.read_csv(J)
    bars = {a: strategy.front_contract_bars(a) for a in df["asset"].unique()}
    print(f"\n{'дата':>10} {'актив':>7} {'z было':>8} {'z стало':>8} {'сторона':>13} "
          f"{'вход':>8} {'выход':>8} {'итог ₽':>9}")
    print("-" * 80)
    for i, r in df.iterrows():
        a, spec = r["asset"], SPECS[r["asset"]]
        d = date.fromisoformat(str(r["date"]))
        sig = strategy.compute(a, bars=bars[a], as_of=d)
        live = pd.notna(r.get("spread_ticks"))
        entry = float(r["price_entry"]) if live else float(sig.price_11)
        old_side = int(r["side"])
        df.at[i, "z"] = round(sig.z, 3)
        df.at[i, "drift_pct"] = round(sig.drift_pct, 3)
        df.at[i, "price_open"] = sig.price_open
        df.at[i, "side"] = sig.side
        df.at[i, "price_entry"] = entry
        qty, ex = int(r["qty"]), r["price_exit"]
        if sig.side and pd.notna(ex):
            g = sig.side * (float(ex) - entry) * spec.point_value * qty
            c = spec.cost_rt(entry) * qty
            df.at[i, "gross_rub"], df.at[i, "cost_rub"], df.at[i, "pnl_rub"] = round(g, 2), round(c, 2), round(g - c, 2)
            df.at[i, "status"] = "закрыто"
        else:
            df.loc[i, ["gross_rub", "cost_rub", "pnl_rub"]] = float("nan")
            df.at[i, "status"] = ("пропуск, цена закрытия записана" if pd.notna(ex)
                                  else ("в позиции" if sig.side else "пропуск"))
        mark = "" if old_side == sig.side else "  ← ИЗМЕНИЛАСЬ"
        side_txt = {1: "ЛОНГ", -1: "ШОРТ", 0: "вне рынка"}
        pnl = df.at[i, "pnl_rub"]
        print(f"{str(r['date']):>10} {a:>7} {float(r['z']):>+8.3f} {sig.z:>+8.3f} "
              f"{side_txt[sig.side]:>13} {entry:>8.3f} "
              f"{(f'{float(ex):.3f}' if pd.notna(ex) else '—'):>8} "
              f"{(f'{pnl:+,.0f}' if pd.notna(pnl) else '—'):>9}{mark}")

    today = str(date.today())
    t = df[(df["date"] == today) & (df["side"] != 0) & df["price_exit"].isna()]
    positions = {r.asset: {"symbol": r.symbol, "side": int(r.side), "qty": int(r.qty),
                           "entry": float(r.price_entry)} for r in t.itertuples()}
    print(f"\nоткрытые позиции на сегодня после пересчёта: {positions or 'нет'}")

    if apply:
        from datetime import datetime
        backup = DATA / f"dawn_journal_before_{datetime.now():%Y%m%d-%H%M%S}.csv"
        shutil.copy(J, backup)
        df.to_csv(J, index=False)
        if (df["date"] == today).any():
            STATE.write_text(json.dumps({"date": today, "positions": positions},
                                        ensure_ascii=False, indent=2), encoding="utf-8")
        old = DATA / "dawn_paper_journal.csv"
        if old.exists():
            old.rename(DATA / "dawn_paper_journal_archive.csv")
        print()
        print(f"ЗАПИСАНО. Копия журнала: {backup.name}")
    else:
        print("\nПробный прогон, ничего не записано. Для записи: --apply")
