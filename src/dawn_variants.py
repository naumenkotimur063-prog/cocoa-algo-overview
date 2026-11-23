"""Реестр вариантов РАССВЕТА.

Все варианты - один и тот же контур (scripts/dawn_live.py, scripts/dawn_paper.py),
различаются только настройками ниже. Вариант выбирается флагом в командной
строке; без флага - основной РАССВЕТ. У каждого варианта свои журнал, состояние
и лог, поэтому варианты тестируются независимо.

  флаг        сигнал                     сигнал в   инструменты   выход
  -           утро 07:00->                11:00      какао, кофе   23:45
  --eve       с закрытия ICE накануне     11:00      какао, кофе   23:45
  --early     утро 07:00->                10:30      какао         23:45
  --iceexit   утро 07:00->                11:00      какао         закрытие ICE
  --early-ice утро 07:00->                10:30      какао         закрытие ICE
  --converge  утро 07:00->                11:00      какао         схождение с ICE,
                                                                   иначе закрытие ICE
  --hybrid    среднее z утра и вечера     11:00      кофе          23:45

Происхождение вариантов - scripts/research_dawn.py и dawn_overnight.py.
"""

from __future__ import annotations

import sys

VARIANTS = {
    "main": dict(flag=None, name="РАССВЕТ", sfx="", mode="morning", cut=660,
                 assets=["COCOA", "COFFEE"], exit="close", since="2026-09-15"),
    "eve": dict(flag="--eve", name="РАССВЕТ С ВЕЧЕРА", sfx="_eve", mode="evening",
                cut=660, assets=["COCOA", "COFFEE"], exit="close", since="2026-09-17"),
    "early": dict(flag="--early", name="РАССВЕТ РАНО", sfx="_early", mode="morning",
                  cut=630, assets=["COCOA"], exit="close", since="2026-09-18"),
    "iceexit": dict(flag="--iceexit", name="РАССВЕТ ДО ICE", sfx="_iceexit",
                    mode="morning", cut=660, assets=["COCOA"], exit="ice",
                    since="2026-09-18"),
    "early_ice": dict(flag="--early-ice", name="РАССВЕТ РАНО ДО ICE", sfx="_early_ice",
                      mode="morning", cut=630, assets=["COCOA"], exit="ice",
                      since="2026-09-18"),
    "converge": dict(flag="--converge", name="РАССВЕТ ДО СХОЖДЕНИЯ", sfx="_converge",
                     mode="morning", cut=660, assets=["COCOA"], exit="converge",
                     since="2026-09-18"),
    "hybrid": dict(flag="--hybrid", name="РАССВЕТ ГИБРИД", sfx="_hybrid", mode="hybrid",
                   cut=660, assets=["COFFEE"], exit="close", since="2026-09-18"),
}


def current(argv: list[str] | None = None) -> dict:
    """Вариант по флагам командной строки. Два флага сразу - ошибка."""
    argv = sys.argv if argv is None else argv
    hits = [v for v in VARIANTS.values() if v["flag"] and v["flag"] in argv]
    if len(hits) > 1:
        sys.exit("Указано несколько вариантов РАССВЕТА: "
                 + ", ".join(v["flag"] for v in hits))
    return hits[0] if hits else VARIANTS["main"]
