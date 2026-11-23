"""Восстановление пропущенных циклов всех ЗАСАД по минутным барам.

Зачем. Архив должен быть полным: у каждой ЗАСАДЫ есть дни до её запуска и
куски дней, когда сессия стартовала поздно или падала (НА РАССВЕТЕ 14.09
стартовала в 14:09, 15.09 упала в 13:29, С ФИЛЬТРОМ 17.09 стартовала в 13:58).

Как. Параметры те же, что у боевого контура: цикл каждые 5 минут с 11:45 до
18:25, отступ 0.4%, ожидание 60 минут, удержание 60 минут. Сторона цикла -
по правилу варианта. Налив ищется по high/low минутных баров. Критерий cross
в теневом журнале смотрит на лучшую встречную цену, которой в барах нет;
его заменяет проход на 2 тика. Калибровка на реальных циклах ЗАСАДЫ:
15.09 до 13:29 журнал 12 сделок -771 руб, бары 12 сделок -755 руб;
14.09 до 14:09 журнал 20 сделок -684 руб, бары 20 сделок -748 руб.

Чего здесь нет и быть не может. Очереди в стакане: queue_ahead пуст,
критерий queue не заполняется. Поэтому восстановленные циклы помечены
mode=reconstructed и годятся для оценки результата, но НЕ для измерения
механики исполнения - ради неё и существует живой теневой режим.

Какие слоты восстанавливаются. День без живых циклов - целиком. День с
живыми циклами - слоты раньше первого живого цикла. Сегодня - только слоты,
чей 120-минутный цикл уже завершился. Повторный запуск ничего не дублирует.

    python scripts/ambush_backfill.py              все варианты, с начала теста
    python scripts/ambush_backfill.py --dry-run    только показать
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import strategy  # noqa: E402
from src.specs import SPECS  # noqa: E402

_argv, sys.argv = sys.argv, [sys.argv[0]]          # ambush_live читает флаги при импорте
_s = importlib.util.spec_from_file_location("ambush_live", ROOT / "scripts" / "ambush_live.py")
al = importlib.util.module_from_spec(_s)
_s.loader.exec_module(al)
sys.argv = _argv

ASSET = "COCOA"
TICK = SPECS[ASSET].tick
OPEN_FIRST, OPEN_LAST, STEP = 11 * 60 + 45, 18 * 60 + 25, 5
DEPTHS = {"touch": 0, "t1": 1, "t3": 3, "t5": 5, "t10": 10, "cross": 2}
DATA = ROOT / "data"
VARIANTS = {"plain": "ambush_journal.csv", "dawn": "ambush_dawn_journal.csv",
            "scale": "ambush_scale_journal.csv", "filter": "ambush_filter_journal.csv",
            "scale_late": "ambush_scale_late_journal.csv"}
NOTE = "восстановлено по минутным барам: cross = проход 2 тика, очереди нет"


def side_for(variant: str, seq: int, z: float | None) -> int:
    if variant == "dawn" and z is not None and abs(z) > al.Z_THRESHOLD:
        fav = 1 if z < 0 else -1
        return fav if seq % al.Z_RATIO != al.Z_RATIO - 1 else -fav
    if variant in ("scale", "scale_late") and z is not None:
        r = al.scale_ratio(z)
        if r > 1:
            fav = 1 if z < 0 else -1
            return fav if seq % (r + 1) != r else -fav
    return -1 if seq % 2 == 0 else 1


def reconstruct_day(d: date, bars: pd.DataFrame, variant: str, z: float | None,
                    before: datetime | None, now: datetime,
                    have: set[str]) -> list[dict]:
    day = bars[bars["date"].dt.date == d].set_index("begin").sort_index()
    if day.empty:
        return []
    rows, seq = [], 0
    for mnt in range(OPEN_FIRST, OPEN_LAST + 1, STEP):
        opened = datetime.combine(d, datetime.min.time()) + timedelta(minutes=mnt)
        if before is not None and opened >= before - timedelta(minutes=2):
            break
        if opened + timedelta(minutes=121) > now:
            break
        if opened.strftime("%Y-%m-%dT%H:%M") in have:
            seq += 1                                 # слот уже есть в журнале
            continue
        prev = day[day.index < opened]
        if prev.empty:
            continue
        ref = float(prev["close"].iloc[-1])

        move60 = None
        ago = day[day.index < opened - timedelta(minutes=60)]
        if not ago.empty:
            move60 = abs(ref / float(ago["close"].iloc[-1]) - 1) * 100
        if variant == "filter" and (move60 is None or move60 < al.MOVE_MIN_PCT):
            continue

        side = side_for(variant, seq, z)
        limit = al.round_away(ref * (1 - side * al.OFFSET_PCT / 100), side, TICK)
        w = day[(day.index >= opened) & (day.index < opened + timedelta(minutes=60))]
        if w.empty:
            continue
        pen = ((w["high"] - limit) / TICK) if side < 0 else ((limit - w["low"]) / TICK)

        row = {c: None for c in al.COLUMNS}
        row.update({
            "cycle_id": f"{opened:%Y%m%d-%H%M%S}-R{seq:03d}", "mode": "reconstructed",
            "day": str(d), "symbol": f"{day['secid'].iloc[-1]}@RTSX", "side": side,
            "opened_at": opened.isoformat(timespec="seconds"), "ref_price": ref,
            "limit_price": limit, "touched": int((pen >= 0).any()),
            "max_pen_ticks": round(float(pen.max()), 1),
            "move60_pct": None if move60 is None else round(move60, 3),
            "closed_at": (opened + timedelta(minutes=120)).isoformat(timespec="seconds"),
            "note": NOTE,
        })
        complete = True
        for crit, depth in DEPTHS.items():
            hit = pen[pen >= depth - 1e-9]
            if hit.empty:
                continue
            ft = hit.index[0]
            ex = day[day.index >= ft + timedelta(minutes=60)]
            if ex.empty:
                complete = False
                break
            row[f"fill_{crit}_at"] = ft.isoformat(timespec="seconds")
            row[f"exit_px_{crit}"] = float(ex["open"].iloc[0])
        if not complete:
            continue
        rows.append(row)
        seq += 1
    return rows


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    start = date.fromisoformat((DATA / "forward_test_start.txt").read_text().strip())
    now = datetime.now()
    bars = strategy.front_contract_bars(ASSET, days=(date.today() - start).days + 90)
    days = sorted(d for d in bars["date"].dt.date.unique() if start <= d <= date.today())

    zs, zs_late = {}, {}                  # z на 11:00 и на 11:45 (ПО ШКАЛЕ 11:45)
    for d in days:
        for store, cut in ((zs, 660), (zs_late, 705)):
            try:
                store[d] = float(strategy.compute(ASSET, bars=bars, as_of=d, cut_min=cut).z)
            except RuntimeError:
                store[d] = None

    for variant, fname in VARIANTS.items():
        path = DATA / fname
        j = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=al.COLUMNS)
        live = j[j["mode"] != "reconstructed"] if not j.empty else j
        recon = j[j["mode"] == "reconstructed"] if not j.empty else j
        have = set(recon["opened_at"].astype(str).str[:16]) if not recon.empty else set()
        added = []
        for d in days:
            lv = live[live["day"] == str(d)] if not live.empty else live
            first = (datetime.fromisoformat(lv["opened_at"].min()) if not lv.empty else None)
            z = (zs_late if variant == "scale_late" else zs).get(d)
            added += reconstruct_day(d, bars, variant, z, first, now, have)

        by_day = pd.Series([r["day"] for r in added]).value_counts().sort_index()
        print(f"{variant:>7}: восстановлено циклов {len(added)}"
              + ("" if by_day.empty else "  " + ", ".join(f"{k[5:]}:{v}" for k, v in by_day.items())))
        if added and not dry:
            out = pd.concat([j, pd.DataFrame(added)], ignore_index=True)
            out = out.reindex(columns=al.COLUMNS).sort_values("opened_at").reset_index(drop=True)
            out.to_csv(path, index=False)
    print("пробный прогон, ничего не записано" if dry else "записано")
