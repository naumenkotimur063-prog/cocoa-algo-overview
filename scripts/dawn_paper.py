"""СТРАТЕГИЯ «РАССВЕТ». ОТЧЁТЫ ПО ЕДИНОМУ ЖУРНАЛУ

С 15.09.2026 у РАССВЕТА ОДИН режим и ОДИН журнал: data/dawn_journal.csv,
который ведёт scripts/dawn_live.py. Раньше этот скрипт считал решения сам,
по полным барам вечером, и 14.09 разошёлся с боевым контуром: кофе z=-0.52
вживую (вне рынка) и z=-1.13 вечером (лонг, +356 руб в отчёте за сделку,
которой не было бы). Два независимых расчёта одного сигнала - это два
разных сигнала.

Теперь здесь только чтение того же журнала и пересчёт на 8 контрактов:

    python scripts/dawn_paper.py signal      сигнал на сегодня (без записи)
    python scripts/dawn_paper.py catchup     заполнить ПРОПУЩЕННЫЕ дни через
                                             dawn_live.recover_day - тот же код
    python scripts/dawn_paper.py report      сводка
    python scripts/dawn_paper.py thresholds  результат при каждом пороге
    python scripts/dawn_paper.py trades      таблицы сделок по порогам

Цена входа - котировка Финама, снятая боевым контуром в 11:00, а если запуск
был пропущен - закрытие бара 10:59. Цена выхода - котировка на 23:45 или
закрытие дня по барам для восстановленных дней.

Прежний бумажный журнал сохранён как data/dawn_paper_journal_archive.csv.
Отправки заявок в этом файле нет.
"""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import strategy  # noqa: E402
from src.specs import SPECS  # noqa: E402

# Вариант РАССВЕТА выбирается флагом (--eve, --early, --iceexit, --hybrid),
# см. src/dawn_variants.py. Флаг переключает сигнал, время сигнала,
# инструменты, выход и ВСЕ файлы. Без флага - основной РАССВЕТ.
from src import dawn_variants  # noqa: E402
V = dawn_variants.current()
MODE = V["mode"]
STRATEGY_NAME = V["name"]
_sfx = V["sfx"]
LIVE_JOURNAL = ROOT / "data" / f"dawn{_sfx}_journal.csv"   # единственный журнал
START_MARK = ROOT / "data" / "forward_test_start.txt"

# Размер позиции подобран так, чтобы обе позиции вместе укладывались
# в лимит просадки 25% от капитала (см. scripts/sizing.py).
CONTRACTS = {"COCOA": 8, "COFFEE": 8}

COLUMNS = ["date", "asset", "symbol", "side", "z", "drift_pct",
           "price_open", "price_11", "price_close",
           "gross_rub", "cost_rub", "pnl_rub", "status", "logged_at", "rules_version"]


def load(for_report: bool = False) -> pd.DataFrame:
    """Боевой журнал в том виде, который ждут отчёты: цена на 11:00, цена
    закрытия и результат на CONTRACTS контрактов, пересчитанный из цен."""
    if not LIVE_JOURNAL.exists():
        return pd.DataFrame(columns=COLUMNS)
    j = pd.read_csv(LIVE_JOURNAL)
    if for_report and "--include-legacy" not in sys.argv:
        if "rules_version" not in j:
            print("Нет наблюдений текущих правил; старый архив: --include-legacy")
            return pd.DataFrame(columns=COLUMNS)
        j = j[j["rules_version"] == strategy.RULES_VERSION]
    out = pd.DataFrame({
        "date": j["date"].astype(str), "asset": j["asset"], "symbol": j["symbol"],
        "side": j["side"].astype(int), "z": j["z"], "drift_pct": j["drift_pct"],
        "price_open": j["price_open"], "price_11": j["price_entry"],
        "price_close": j["price_exit"], "logged_at": j["logged_at"],
        "rules_version": j["rules_version"] if "rules_version" in j else None,
    })
    gross, cost = [], []
    for r in out.itertuples():
        if r.side and pd.notna(r.price_close) and pd.notna(r.price_11):
            spec, n = SPECS[r.asset], CONTRACTS[r.asset]
            gross.append(r.side * (r.price_close - r.price_11) * spec.point_value * n)
            cost.append(spec.cost_rt(r.price_11) * n)
        else:
            gross.append(np.nan); cost.append(np.nan)
    out["gross_rub"] = np.round(gross, 2)
    out["cost_rub"] = np.round(cost, 2)
    out["pnl_rub"] = out["gross_rub"] - out["cost_rub"]
    out["status"] = np.where(out["price_close"].isna(), "в позиции" ,
                             np.where(out["side"] != 0, "закрыто", "пропуск"))
    out.loc[out["price_close"].isna() & (out["side"] == 0), "status"] = "ждёт закрытия"
    return out.reindex(columns=COLUMNS).sort_values(["date", "asset"]).reset_index(drop=True)


def cmd_signal() -> None:
    for asset in V["assets"]:
        try:
            print(strategy.compute(asset, mode=MODE, cut_min=V["cut"]).describe(), "\n")
        except RuntimeError as e:
            print(f"{asset}: {e}\n")


def cmd_catchup() -> None:
    """Заполнить дни, за которые в журнале нет записи (сервер лежал, сбой ISS).

    Своего расчёта здесь нет: вызывается dawn_live.recover_day, тот же код,
    что восстанавливает пропуск вручную. Выходные пропускаются; праздник
    recover_day распознаёт сам - ISS не отдаёт за него баров.
    """
    import importlib.util
    spec_ = importlib.util.spec_from_file_location(
        "dawn_live", ROOT / "scripts" / "dawn_live.py")
    live = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(live)

    start = date.fromisoformat(START_MARK.read_text(encoding="utf-8").strip())
    have = set(load()["date"])
    now = datetime.now()
    added, d = 0, start
    while d <= date.today():
        over = d < date.today() or now.hour * 60 + now.minute >= 23 * 60 + 45
        if d.weekday() < 5 and str(d) not in have and over:
            print(f"{d}: записи нет, восстанавливаю")
            added += live.recover_day(d)
        d = date.fromordinal(d.toordinal() + 1)
    print(f"Восстановлено записей: {added}. Заявки не отправлялись.")


def cmd_report() -> None:
    j = load(for_report=True)
    if j.empty:
        print("Новых наблюдений пока нет. Архив прежних правил: --include-legacy")
        return

    print(f"Записей: {len(j)}   сделок закрыто: {(j['status'] == 'закрыто').sum()}   "
          f"пропусков: {(j['status'] == 'пропуск').sum()}")
    print(f"Период: {j['date'].min()} .. {j['date'].max()}")
    since = max(V["since"], strategy.CURRENT_RULES_SINCE)
    print(f"{STRATEGY_NAME}. Порог входа {strategy.ENTRY_Z}, вживую с {since}; "
          f"более ранние дни пересчитаны задним числом.")
    print()

    done = j[j["status"] == "закрыто"].copy()
    if done.empty:
        print("Закрытых сделок пока нет.")
        return
    done["pnl_rub"] = done["pnl_rub"].astype(float)

    print(f"{'актив':>8} {'сделок':>8} {'итог':>12} {'средняя':>10} "
          f"{'winrate':>9} {'просадка':>11}")
    print("-" * 62)
    for asset, g in done.groupby("asset"):
        eq = g["pnl_rub"].cumsum()
        print(f"{asset:>8} {len(g):>8} {g['pnl_rub'].sum():>+11,.0f}₽ "
              f"{g['pnl_rub'].mean():>+9,.0f}₽ {(g['pnl_rub'] > 0).mean() * 100:>8.1f}% "
              f"{(eq.cummax() - eq).max():>10,.0f}₽")

    total = done.groupby("date")["pnl_rub"].sum()
    eq = total.cumsum()
    print(f"{'ВСЕГО':>8} {len(done):>8} {done['pnl_rub'].sum():>+11,.0f}₽ "
          f"{done['pnl_rub'].mean():>+9,.0f}₽ "
          f"{(done['pnl_rub'] > 0).mean() * 100:>8.1f}% "
          f"{(eq.cummax() - eq).max():>10,.0f}₽")

    print("\nОжидания из бэктеста для сравнения:")
    print("  какао, порог 0.75: 215 сделок за 585 дней, +94.6%, Sharpe 1.31")
    print("  кофе,  порог 0.75: 153 сделки за 415 дней, +55.0%, Sharpe 1.33, "
          "последние 40% истории -1.4% - не подтверждён")

    print("\nПоследние записи:")
    cols = ["date", "asset", "side", "z", "price_11", "price_close", "pnl_rub"]
    print(j[cols].tail(10).to_string(index=False))


THRESHOLDS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]


def pnl_at(j: pd.DataFrame, asset: str, thr: float) -> pd.Series:
    """Результат по дням, как если бы порогом входа было thr.

    Восстанавливается из журнала целиком: z, цена на 11:00 и цена закрытия
    записываются КАЖДЫЙ день, включая дни без сделки. Поэтому пересчёт под
    любой порог - это не новая гипотеза, а другое прочтение тех же наблюдений.
    """
    g = j[j["asset"] == asset].dropna(subset=["z", "price_11", "price_close"])
    if g.empty:
        return pd.Series(dtype=float)

    spec, n = SPECS[asset], CONTRACTS[asset]
    z = g["z"].astype(float)
    side = np.where(z > thr, -1, np.where(z < -thr, 1, 0))
    move = (g["price_close"].astype(float) - g["price_11"].astype(float))
    px = g["price_11"].astype(float)
    pnl = (side * move * spec.point_value * n
           - np.abs(side) * px.map(spec.cost_rt).to_numpy() * n)
    return pd.Series(pnl.to_numpy(), index=pd.to_datetime(g["date"]))


def cmd_trades() -> None:
    """Подробные таблицы сделок - отдельная на каждый порог входа.

    Журнал хранит z и обе цены за КАЖДЫЙ день, включая дни без сделки, поэтому
    полная карточка сделки восстанавливается при любом пороге, а не только итог.
    Основной порог помечен: остальные таблицы - гипотетический расчёт, выбирать
    по ним лучший нельзя, это была бы подгонка под собственные наблюдения.
    """
    j = load(for_report=True)
    if j.empty:
        print("Журнал пуст. Запусти «catchup».")
        return

    j = j.dropna(subset=["z", "price_11", "price_close"]).copy()
    j["z"] = j["z"].astype(float)
    print(f"Дней в журнале: {j['date'].nunique()}  "
          f"({j['date'].min()} .. {j['date'].max()})")
    hhmm = f"{V['cut'] // 60:02d}:{V['cut'] % 60:02d}"
    exit_txt = ("на закрытии ICE" if V["exit"] == "ice"
                else "на закрытии сессии в 23:45 МСК")
    print(f"{STRATEGY_NAME}: вход в {hhmm} МСК, выход {exit_txt}.")
    print()

    for thr in THRESHOLDS:
        side = np.where(j["z"] > thr, -1, np.where(j["z"] < -thr, 1, 0))
        tr = j[side != 0].copy()
        tr["side"] = side[side != 0]

        mark = "  <-- ОСНОВНОЙ" if thr == strategy.ENTRY_Z else ""
        title = f"ПОРОГ |z| > {thr}{mark}"
        print(f"{title}\n{'=' * 104}")

        if tr.empty:
            print("сделок не было\n")
            continue

        rows, tot_rub, tot_pct = [], 0.0, 0.0
        for _, r in tr.iterrows():
            spec, n = SPECS[r["asset"]], CONTRACTS[r["asset"]]
            entry, exit_ = float(r["price_11"]), float(r["price_close"])
            notional = entry * spec.point_value * n
            net = (r["side"] * (exit_ - entry) * spec.point_value * n
                   - spec.cost_rt(entry) * n)
            pct = net / notional * 100
            tot_rub += net
            tot_pct += pct
            rows.append({
                "дата": r["date"], "актив": spec.name,
                "сторона": "ЛОНГ" if r["side"] > 0 else "ШОРТ",
                "конт.": n, "вход": f"{entry:.3f}", "выход": f"{exit_:.3f}",
                "время входа": f"{r['date']} {V['cut'] // 60:02d}:{V['cut'] % 60:02d}",
                "z": f"{r['z']:+.2f}",
                "PnL, ₽": f"{net:+,.0f}", "PnL, %": f"{pct:+.2f}",
            })

        print(pd.DataFrame(rows).to_string(index=False))
        wins = sum(1 for x in rows if float(x["PnL, ₽"].replace(",", "")) > 0)
        print(f"\nитого {len(rows)} сделок: {tot_rub:+,.0f} ₽, "
              f"суммарно {tot_pct:+.2f}% от номинала, "
              f"прибыльных {wins} из {len(rows)}, "
              f"средняя {tot_rub / len(rows):+,.0f} ₽\n")

    print("=" * 104)
    print("Таблицы при разных порогах - это одни и те же дни, прочитанные")
    print("по-разному. Выбирать лучший порог по ним нельзя: настоящую проверку")
    print("даёт только то, положителен ли результат на ВСЁМ диапазоне.")


def cmd_thresholds() -> None:
    j = load(for_report=True)
    if j.empty:
        print("Журнал пуст. Запусти «catchup».")
        return

    days = j["date"].nunique()
    print(f"Дней наблюдений: {days}   ({j['date'].min()} .. {j['date'].max()})")
    print("\nЧто было бы при каждом пороге. Порог 1.0 задан заранее и является")
    print("основной гипотезой; остальные строки показывают, устойчив ли сигнал.\n")

    for asset in V["assets"]:
        sub = j[j["asset"] == asset]
        if sub.empty:
            continue
        print(f"{SPECS[asset].name.upper()} ({asset})")
        print(f"{'порог':>7} {'сделок':>8} {'% дней':>8} {'итог':>12} "
              f"{'средняя':>10} {'winrate':>9} {'просадка':>11}")
        print("-" * 70)
        for thr in THRESHOLDS:
            p = pnl_at(j, asset, thr)
            tr = p[p != 0]
            if tr.empty:
                print(f"{thr:>7} {0:>8}   — сделок не было")
                continue
            eq = p.cumsum()
            mark = "  <- основной" if thr == strategy.ENTRY_Z else ""
            print(f"{thr:>7} {len(tr):>8} {len(tr) / len(p) * 100:>7.0f}% "
                  f"{tr.sum():>+11,.0f}₽ {tr.mean():>+9,.0f}₽ "
                  f"{(tr > 0).mean() * 100:>8.1f}% "
                  f"{(eq.cummax() - eq).max():>10,.0f}₽{mark}")
        print()

    print("ОБА ИНСТРУМЕНТА ВМЕСТЕ")
    print(f"{'порог':>7} {'сделок':>8} {'итог':>12} {'средняя':>10} "
          f"{'winrate':>9} {'просадка':>11}")
    print("-" * 62)
    for thr in THRESHOLDS:
        parts = [pnl_at(j, a, thr) for a in V["assets"]]
        parts = [p for p in parts if not p.empty]
        if not parts:
            continue
        allp = pd.concat(parts)
        tr = allp[allp != 0]
        if tr.empty:
            continue
        eq = allp.groupby(level=0).sum().sort_index().cumsum()
        mark = "  <- основной" if thr == strategy.ENTRY_Z else ""
        print(f"{thr:>7} {len(tr):>8} {tr.sum():>+11,.0f}₽ {tr.mean():>+9,.0f}₽ "
              f"{(tr > 0).mean() * 100:>8.1f}% "
              f"{(eq.cummax() - eq).max():>10,.0f}₽{mark}")

    print("\nВАЖНО: выбирать лучший порог ПО ЭТОЙ ЖЕ таблице нельзя - это будет")
    print("подгонка под собственные наблюдения. Таблица отвечает на другой вопрос:")
    print("положителен ли результат на всём диапазоне порогов. Если да - сигнал")
    print("устойчив. Если только в одной точке - это шум, и его видно сразу.")


COMMANDS = {"signal": cmd_signal, "catchup": cmd_catchup, "report": cmd_report,
            "thresholds": cmd_thresholds, "trades": cmd_trades}

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in COMMANDS:
        print(__doc__)
        raise SystemExit(2)
    if cmd == "catchup":
        from src.storage import FileLock
        with FileLock(LIVE_JOURNAL.with_suffix(".process.lock")):
            COMMANDS[cmd]()
    else:
        COMMANDS[cmd]()
