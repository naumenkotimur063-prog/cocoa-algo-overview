"""Пересчёт форвард-теста с 08.09 по журналам и сверка с бэктестом (18.09.2026).

Что проверяется.
  1. ЗАСАДЫ. В archive_summary выход считался пассивным (без полспреда), а
     выход по рынку. Здесь издержки: вход пассивный, выход по рынку. Плюс
     счёт "один контракт": циклы журнала идут внахлёст, и сумма по ним не
     доходность. Берём цикл, только если прошлый уже закончился (налили -
     после выхода, нет - после окна ожидания). Решение только по прошлому.
  2. Сверка с бэктестом (scripts/backtest_all.py) на тех же днях: если журнал
     и симуляция расходятся систематически, ошибка в одном из них.
  3. РАССВЕТЫ - из журналов, как в архиве, и тот же расчёт бэктестом.

    python scripts/forward_recheck.py [каталог_журналов]
Каталог по умолчанию - data/. Бэктест должен быть посчитан заранее.
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import dawn_variants  # noqa: E402
from src.specs import SPECS  # noqa: E402

_s = importlib.util.spec_from_file_location("backtest_all", ROOT / "scripts" / "backtest_all.py")
bt = importlib.util.module_from_spec(_s)
_s.loader.exec_module(bt)

DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data"
OUT = ROOT / "data" / "backtest_all"
START = "2026-09-08"
AMB = {"ЗАСАДА": "ambush_journal.csv", "НА РАССВЕТЕ": "ambush_dawn_journal.csv",
       "ПО ШКАЛЕ": "ambush_scale_journal.csv", "ПО ШКАЛЕ 11:45": "ambush_scale_late_journal.csv",
       "С ФИЛЬТРОМ": "ambush_filter_journal.csv"}


def ambush_journal(name: str) -> pd.DataFrame:
    spec = SPECS["COCOA"]
    d = pd.read_csv(DATA / AMB[name])
    d = d[~d["note"].astype(str).str.startswith("прервано") & (d["day"] >= START)].copy()
    d["opened"] = pd.to_datetime(d["opened_at"])
    d["fill"] = pd.to_datetime(d["fill_cross_at"])
    f = d["fill"].notna() & d["exit_px_cross"].notna()
    lim = d["limit_price"]
    d["gross"] = np.where(f, d["side"] * (d["exit_px_cross"] / lim - 1) * 100, np.nan)
    d["net_old"] = d["gross"] - lim.map(lambda p: spec.cost_pct(p, True, True))
    d["net"] = d["gross"] - lim.map(lambda p: spec.cost_pct(p, True, False))
    return d.sort_values("opened").reset_index(drop=True)


def one_contract(d: pd.DataFrame) -> pd.DataFrame:
    keep, busy = [], None
    for i, r in d.iterrows():
        if busy is not None and r["opened"].date() == busy.date() and r["opened"] < busy:
            continue
        keep.append(i)
        busy = (r["fill"] + pd.Timedelta(minutes=60)) if pd.notna(r["fill"]) \
            else r["opened"] + pd.Timedelta(minutes=60)
    return d.loc[keep]


def main() -> None:
    S = pd.read_parquet(OUT / "ambush_slots.parquet")
    S = S[S["d"] >= date.fromisoformat(START)]
    bars = bt.load_bars("COCOA")
    tab = bt.day_table(bars)
    rows, daily = [], {}
    for name in AMB:
        d = ambush_journal(name)
        tr = d[d["gross"].notna()]
        one = one_contract(d)
        one_tr = one[one["gross"].notna()]
        live = tr[tr["mode"] != "reconstructed"]
        rec = tr[tr["mode"] == "reconstructed"]
        sim = bt.ambush_run(name, S, tab, one=False)
        sim_one = bt.ambush_run(name, S, tab, one=True)
        common = sorted(set(tr["day"]) & {str(x) for x in sim["d"]})
        j_c = tr[tr["day"].isin(common)]
        s_c = sim[sim["d"].astype(str).isin(common)]
        rows.append({
            "модель": name, "дней": tr["day"].nunique(),
            "сделок": len(tr), "живых": len(live), "восстановл.": len(rec),
            "на_сделку_было_%": tr["net_old"].mean(), "на_сделку_%": tr["net"].mean(),
            "до_издержек_%": tr["gross"].mean(),
            "живые_на_сделку_%": live["net"].mean() if len(live) else np.nan,
            "восст_на_сделку_%": rec["net"].mean() if len(rec) else np.nan,
            "сумма_внахлёст_%": tr["net"].sum(),
            "1контракт_сделок": len(one_tr), "1контракт_итог_%": one_tr["net"].sum(),
            "1контракт_на_сделку_%": one_tr["net"].mean(),
            "сверка_дней": len(common), "журнал_на_сделку_%": j_c["net"].mean(),
            "бэктест_на_сделку_%": s_c["net"].mean(),
            "бэктест_1контракт_итог_%": sim_one[sim_one["d"].astype(str).isin(common)]["net"].sum(),
            "журнал_1контракт_итог_%": one_tr[one_tr["day"].isin(common)]["net"].sum(),
        })
        daily[f"ЗАСАДА {name}"] = one_tr.groupby("day")["net"].sum()
        daily[f"ЗАСАДА {name} внахлёст"] = tr.groupby("day")["net"].sum()
    amb = pd.DataFrame(rows)

    # РАССВЕТЫ: журнал против бэктеста
    bt_daily = pd.read_csv(OUT / "daily.csv", index_col=0)
    drows = []
    for v in dawn_variants.VARIANTS.values():
        j = pd.read_csv(DATA / f"dawn{v['sfx']}_journal.csv")
        for asset in v["assets"]:
            spec = SPECS[asset]
            g = j[(j["asset"] == asset) & (j["date"] >= START)]
            t = g[(g["side"] != 0) & g["price_exit"].notna()]
            ret = (t["side"] * (t["price_exit"] / t["price_entry"] - 1) * 100
                   - t["price_entry"].map(spec.cost_pct))
            key = (f"РАССВЕТ {v['name'][8:]} / {spec.name}" if v["name"] != "РАССВЕТ"
                   else f"РАССВЕТ / {spec.name}")
            b = bt_daily[key] if key in bt_daily else pd.Series(dtype=float)
            b = b[(b.index >= START)].dropna()
            jd = pd.Series(ret.to_numpy(), index=t["date"]).groupby(level=0).sum()
            both = sorted(set(b.index) & set(g["date"]))
            diff = [d for d in both if abs(jd.get(d, 0.0) - b.get(d, 0.0)) > 0.05]
            opened = g[(g["side"] != 0) & g["price_exit"].isna()]
            drows.append({"модель": key, "дней": g["date"].nunique(), "сделок": len(t),
                          "итог_%": ret.sum(), "на_сделку_%": ret.mean() if len(t) else np.nan,
                          "открыто": len(opened),
                          "бэктест_итог_%_те_же_дни": b[b.index.isin(both)].sum(),
                          "расхождения": ", ".join(f"{d[5:]}: журнал {jd.get(d, 0):+.2f} / бт {b.get(d, 0):+.2f}"
                                                   for d in diff)})
            daily[key] = jd
    dawn = pd.DataFrame(drows)

    amb.to_csv(OUT / "forward_ambush.csv", index=False)
    dawn.to_csv(OUT / "forward_dawn.csv", index=False)
    pd.DataFrame(daily).sort_index().to_csv(OUT / "forward_daily.csv")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 200)
    print(amb.round(3).T.to_string())
    print()
    print(dawn.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
