"""Сводка архива по ВСЕМ стратегиям: результат по дням.

    python scripts/archive_summary.py          в процентах (по умолчанию)
    python scripts/archive_summary.py --rub    в рублях на 8 контрактов

Процент - от номинала позиции: результат сделки после издержек, делённый на
цену входа x стоимость пункта x число контрактов. Если за день сделок
несколько, их проценты складываются.

РАССВЕТЫ - из их журналов (порог 0.75). ЗАСАДЫ - из теневых журналов,
критерий налива cross; в скобках - сколько сделок дня восстановлено по
минутным барам. У ЗАСАД циклы идут внахлёст, поэтому сумма процентов за день
НЕ равна доходности на капитал: это сумма результатов отдельных сделок.
Все сделки гипотетические: заявки не отправлялись.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import dawn_variants  # noqa: E402
from src.specs import SPECS  # noqa: E402

DATA = ROOT / "data"
QTY = 8
RUB = "--rub" in sys.argv


def dawn_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    cols, counts = {}, {}
    for v in dawn_variants.VARIANTS.values():
        path = DATA / f"dawn{v['sfx']}_journal.csv"
        if not path.exists():
            continue
        j = pd.read_csv(path)
        for asset in v["assets"]:
            spec = SPECS[asset]
            g = j[(j["asset"] == asset) & (j["side"] != 0) & j["price_exit"].notna()]
            rub = (g["side"] * (g["price_exit"] - g["price_entry"]) * spec.point_value * QTY
                   - g["price_entry"].map(spec.cost_rt) * QTY)
            val = rub if RUB else rub / (g["price_entry"] * spec.point_value * QTY) * 100
            name = f"{v['name']} / {spec.name}"
            days = sorted(set(j[j["asset"] == asset]["date"]))
            cols[name] = pd.Series(val.to_numpy(), index=g["date"]).groupby(level=0).sum() \
                .reindex(days, fill_value=0.0)
            counts[name] = pd.Series(1, index=g["date"]).groupby(level=0).sum() \
                .reindex(days, fill_value=0)
    return pd.DataFrame(cols), pd.DataFrame(counts).fillna(0).astype(int)


def ambush_table() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    spec = SPECS["COCOA"]
    names = {"ambush_journal.csv": "ЗАСАДА", "ambush_dawn_journal.csv": "НА РАССВЕТЕ",
             "ambush_scale_journal.csv": "ПО ШКАЛЕ", "ambush_filter_journal.csv": "С ФИЛЬТРОМ",
             "ambush_scale_late_journal.csv": "ПО ШКАЛЕ 11:45"}
    val, recon, n = {}, {}, {}
    for fname, name in names.items():
        path = DATA / fname
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d = d[~d["note"].astype(str).str.startswith("прервано")]
        f = d[d["fill_cross_at"].notna() & d["exit_px_cross"].notna()]
        rub = (f["side"] * (f["exit_px_cross"] - f["limit_price"]) * spec.point_value * QTY
               # вход пассивный, выход по рынку - полспреда платим (до 18.09
               # стояло True, True: выход считался пассивным, ~0.01% в пользу)
               - f["limit_price"].apply(lambda p: spec.cost_rt(p, True, False)) * QTY)
        v = rub if RUB else rub / (f["limit_price"] * spec.point_value * QTY) * 100
        val[name] = v.groupby(f["day"]).sum()
        recon[name] = (f["mode"] == "reconstructed").groupby(f["day"]).sum()
        n[name] = f.groupby("day").size()
    return (pd.DataFrame(val).fillna(0.0), pd.DataFrame(recon).fillna(0).astype(int),
            pd.DataFrame(n).fillna(0).astype(int))


def new_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """ЗАСАДА НА ЗАКАТЕ и ПОЛДЕНЬ: у них свои журналы со своим форматом."""
    cols, counts = {}, {}
    for fname, label in (("dusk_journal.csv", "ЗАКАТ"), ("dusk_morning_journal.csv", "ТИШИНА утро")):
        dusk = DATA / fname
        if not dusk.exists():
            continue
        j = pd.read_csv(dusk)
        j = j[(j["side"] != 0) & j["pnl_pct"].notna()]
        for asset, g in j.groupby("asset"):
            spec = SPECS[asset]
            val = g["pnl_rub"] * QTY if RUB else g["pnl_pct"]
            name = f"{label} / {spec.name}"
            cols[name] = val.groupby(g["day"]).sum()
            counts[name] = val.groupby(g["day"]).size()
    noon = DATA / "noon_journal.csv"
    if noon.exists():
        j = pd.read_csv(noon)
        t = j[(j["side"] != 0) & j["pnl_pct"].notna()]
        name = "ПОЛДЕНЬ / какао"
        val = t["pnl_rub"] * QTY if RUB else t["pnl_pct"]
        days = sorted(set(j["date"].astype(str)))
        cols[name] = (pd.Series(val.to_numpy(), index=t["date"]).groupby(level=0).sum()
                      .reindex(days, fill_value=0.0))
        counts[name] = (pd.Series(1, index=t["date"]).groupby(level=0).sum()
                        .reindex(days, fill_value=0))
    if not cols:
        return pd.DataFrame(), pd.DataFrame()
    return (pd.DataFrame(cols).fillna(0.0),
            pd.DataFrame(counts).fillna(0).astype(int))


def fmt(v: float) -> str:
    return f"{v:+,.0f}" if RUB else f"{v:+.2f}%"


def show(df: pd.DataFrame, n: pd.DataFrame, marks: pd.DataFrame | None = None) -> None:
    w = 16
    line = "-" * (11 + (w + 1) * len(df.columns))
    print(f"{'дата':>10} " + "".join(f"{c[:w]:>{w + 1}}" for c in df.columns))
    print(line)
    for day, row in df.iterrows():
        cells = []
        for c in df.columns:
            m = ""
            if marks is not None and c in marks and day in marks.index and marks.loc[day, c]:
                m = f"({marks.loc[day, c]})"
            cells.append(fmt(row[c]) + m)
        print(f"{day:>10} " + "".join(f"{x:>{w + 1}}" for x in cells))
    print(line)
    print(f"{'ИТОГО':>10} " + "".join(f"{fmt(df[c].sum()):>{w + 1}}" for c in df.columns))
    print(f"{'сделок':>10} " + "".join(f"{int(n[c].sum()):>{w + 1}}" for c in df.columns))
    if not RUB:
        print(f"{'на сделку':>10} " + "".join(
            f"{(df[c].sum() / n[c].sum() if n[c].sum() else 0):>+{w}.3f}%" for c in df.columns))


if __name__ == "__main__":
    unit = "руб на 8 контрактов" if RUB else "% от номинала позиции"
    print(f"РАССВЕТЫ, {unit}, по дням")
    p, n = dawn_table()
    show(p, n)
    print(f"\nЗАСАДЫ, {unit}, по дням (в скобках - сделок, восстановленных по барам)")
    p, r, n = ambush_table()
    show(p, n, r)
    p, n = new_table()
    if not p.empty:
        print(f"\nНОВЫЕ ТЕНИ, {unit}, по дням")
        print("ЗАКАТ и ТИШИНА - заявки на 1% там, где ICE закрыта (вечер и утро);")
        print("ПОЛДЕНЬ - пробой диапазона 11:45-12:44.")
        show(p, n)
