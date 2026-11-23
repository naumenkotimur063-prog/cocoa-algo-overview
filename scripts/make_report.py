"""Генерирует HTML-отчёт reports/backtest_report.html из data/backtest_all/*.csv.

Сначала: python scripts/backtest_all.py и python scripts/forward_recheck.py.
Смотреть: python -m http.server 8765 --bind 127.0.0.1 -d reports
"""
import html
import math
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(r"C:\projects\cocoa-algo\data\backtest_all")
OUT = Path(__file__).resolve().parents[1] / "reports" / "backtest_report.html"
OUT.parent.mkdir(exist_ok=True)

sm = pd.read_csv(SRC / "summary.csv")
daily = pd.read_csv(SRC / "daily.csv", index_col=0, parse_dates=True)
fa = pd.read_csv(SRC / "forward_ambush.csv")
fd = pd.read_csv(SRC / "forward_dawn.csv")
fdl = pd.read_csv(SRC / "forward_daily.csv", index_col=0)

e = html.escape


def pc(v, digits=2, sign=True, cls=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '<span class="na">—</span>'
    s = f"{v:+.{digits}f}%" if sign else f"{v:.{digits}f}%"
    s = s.replace("-", "−")
    if not cls:
        return s
    c = "pos" if v > 0.0005 else ("neg" if v < -0.0005 else "")
    return f'<span class="{c}">{s}</span>'


def num(v, digits=2, sign=True):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '<span class="na">—</span>'
    s = f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"
    return s.replace("-", "−")


def short(m):
    return m.replace("РАССВЕТ ", "").replace(" / ", " · ") if m != "РАССВЕТ / какао" and m != "РАССВЕТ / кофе" \
        else m.replace(" / ", " · ")


# ---------------------------------------------------------------- графики
def spark(series: pd.Series, w=300, h=120, pad=(8, 8, 22, 40)):
    """Кривая накопленного итога в % с осями. pad = top,right,bottom,left."""
    s = series.dropna()
    cum = s.cumsum()
    cum = pd.concat([pd.Series([0.0], index=[cum.index[0] - pd.Timedelta(days=1)]), cum])
    t, r, b, l = pad
    lo, hi = min(0.0, cum.min()), max(0.0, cum.max())
    span = hi - lo or 1
    step = [5, 10, 20, 25, 50, 100, 200, 500, 1000][np.searchsorted([5, 10, 20, 25, 50, 100, 200, 500, 1000], span / 3.5)]
    ticks = np.arange(math.floor(lo / step) * step, math.ceil(hi / step) * step + step / 2, step)
    lo, hi = ticks[0], ticks[-1]
    x0, x1 = cum.index[0].value, cum.index[-1].value
    X = lambda v: l + (v - x0) / (x1 - x0) * (w - l - r)
    Y = lambda v: t + (hi - v) / (hi - lo) * (h - t - b)
    pts = " ".join(f"{X(i.value):.1f},{Y(v):.1f}" for i, v in cum.items())
    area = f"{X(x0):.1f},{Y(0):.1f} {pts} {X(x1):.1f},{Y(0):.1f}"
    g = [f'<line class="gl" x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
         f'<text class="tick" x="{l - 6}" y="{Y(v) + 3.5:.1f}" text-anchor="end">{int(v):+d}%</text>'.replace("+0%", "0%").replace("-", "−")
         for v in ticks]
    years = sorted({d.year for d in cum.index})
    xl = []
    for yv in years:
        d = pd.Timestamp(f"{yv}-01-01")
        if x0 < d.value < x1:
            xl.append(f'<line class="gl" x1="{X(d.value):.1f}" x2="{X(d.value):.1f}" y1="{t}" y2="{h - b}"/>'
                      f'<text class="tick" x="{X(d.value):.1f}" y="{h - 6}" text-anchor="middle">{yv}</text>')
    xl.append(f'<text class="tick" x="{l}" y="{h - 6}" text-anchor="start">{cum.index[1]:%m.%y}</text>')
    xl.append(f'<text class="tick" x="{w - r}" y="{h - 6}" text-anchor="end">{cum.index[-1]:%m.%y}</text>')
    fin = cum.iloc[-1]
    cls = "up" if fin >= 0 else "down"
    return (f'<svg viewBox="0 0 {w} {h}" class="chart {cls}" role="img" '
            f'aria-label="накопленный итог {fin:+.1f}%">'
            + "".join(g) + "".join(xl)
            + f'<line class="zero" x1="{l}" x2="{w - r}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>'
            + f'<polygon class="area" points="{area}"/><polyline class="line" points="{pts}"/>'
            + f'<circle class="dot" cx="{X(x1):.1f}" cy="{Y(fin):.1f}" r="3"/></svg>')


def multi(cols, w=720, h=260, pad=(12, 16, 26, 52)):
    cums = {c: daily[c].fillna(0).cumsum() for c in cols}
    t, r, b, l = pad
    lo = min(min(v.min() for v in cums.values()), 0)
    hi = max(max(v.max() for v in cums.values()), 0)
    step = 50
    ticks = np.arange(math.floor(lo / step) * step, math.ceil(hi / step) * step + 1, step)
    lo, hi = ticks[0], ticks[-1]
    idx = daily.index
    x0, x1 = idx[0].value, idx[-1].value
    X = lambda v: l + (v - x0) / (x1 - x0) * (w - l - r)
    Y = lambda v: t + (hi - v) / (hi - lo) * (h - t - b)
    parts = []
    for v in ticks:
        parts.append(f'<line class="gl" x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                     f'<text class="tick" x="{l - 6}" y="{Y(v) + 3.5:.1f}" text-anchor="end">'
                     f'{("0" if v == 0 else f"{int(v):+d}").replace("-", "−")}%</text>')
    for yv in (2025, 2026):
        d = pd.Timestamp(f"{yv}-01-01").value
        parts.append(f'<line class="gl" x1="{X(d):.1f}" x2="{X(d):.1f}" y1="{t}" y2="{h - b}"/>'
                     f'<text class="tick" x="{X(d):.1f}" y="{h - 8}" text-anchor="middle">{yv}</text>')
    parts.append(f'<line class="zero" x1="{l}" x2="{w - r}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    for k, (c, s) in enumerate(cums.items()):
        pts = " ".join(f"{X(i.value):.1f},{Y(v):.1f}" for i, v in s.items())
        parts.append(f'<polyline class="ml s{k}" points="{pts}"/>')
        parts.append(f'<text class="endlab s{k}" x="{w - r - 4}" y="{Y(s.iloc[-1]) - 5:.1f}" '
                     f'text-anchor="end">{e(c.replace("ЗАСАДА ", "", 1))}</text>' if False else "")
    return f'<svg viewBox="0 0 {w} {h}" class="chart wide" role="img" aria-label="ЗАСАДЫ, один контракт">{"".join(parts)}</svg>'


# ---------------------------------------------------------------- таблицы
dawn = sm[sm["семейство"] == "РАССВЕТ"]
amb = sm[sm["семейство"] == "ЗАСАДА"]

dawn_rows = []
for _, r in dawn.iterrows():
    cmp_ = r["модель"].startswith("  ")
    name = "ДО ICE на тех же днях" if cmp_ else short(r["модель"])
    dawn_rows.append(
        f'<tr class="{"sub" if cmp_ else ""}"><th scope="row">{e(name)}</th>'
        f'<td>{r["с"][2:7].replace("-", ".")}</td><td>{int(r["сделок"])}</td>'
        f'<td>{pc(r["итог_%"], 1)}</td><td>{pc(r["на_сделку_%"], 2)}</td><td>{r["win_%"]:.0f}%</td>'
        f'<td>{num(r["sharpe"])}</td><td>{num(r["t_дней"])}</td><td>{pc(r["просадка_%"], 1)}</td>'
        f'<td>{pc(r["1я_пол_%"], 1)}</td><td>{pc(r["2я_пол_%"], 1)}</td></tr>')

cards = []
for _, r in dawn.iterrows():
    if r["модель"].startswith("  "):
        continue
    col = r["модель"]
    cards.append(f'<figure class="card"><figcaption><span>{e(short(col))}</span>'
                 f'<b>{pc(r["итог_%"], 1)}</b></figcaption>{spark(daily[col])}'
                 f'<p class="cap">Sharpe {num(r["sharpe"])} · сделок {int(r["сделок"])} · '
                 f'просадка {pc(r["просадка_%"], 1, cls=False)}</p></figure>')

amb_rows = []
names = ["ЗАСАДА", "НА РАССВЕТЕ", "ПО ШКАЛЕ", "ПО ШКАЛЕ 11:45", "С ФИЛЬТРОМ"]
for k, n in enumerate(names):
    a = amb[amb["модель"] == f"{n} (все циклы)"].iloc[0]
    o = amb[amb["модель"] == f"{n} (один контракт)"].iloc[0]
    amb_rows.append(
        f'<tr><th scope="row"><i class="sw s{k}"></i>{e(n)}</th>'
        f'<td>{int(a["сделок"]):,}</td><td>{pc(a["до_издержек_%"], 3)}</td><td>{pc(a["на_сделку_%"], 3)}</td>'
        f'<td class="sep">{int(o["сделок"]):,}</td><td>{pc(o["на_сделку_%"], 3)}</td><td>{pc(o["итог_%"], 0)}</td>'
        f'<td>{num(o["sharpe"])}</td><td>{num(o["t_дней"])}</td>'
        f'<td>{pc(o["1я_пол_%"], 0)}</td><td>{pc(o["2я_пол_%"], 0)}</td></tr>'.replace(",", " "))

fwd_dawn_rows = []
for _, r in fd.iterrows():
    fwd_dawn_rows.append(
        f'<tr><th scope="row">{e(short(r["модель"]))}</th><td>{int(r["сделок"])}</td>'
        f'<td>{pc(r["итог_%"], 2)}</td><td>{pc(r["на_сделку_%"], 2)}</td>'
        f'<td>{pc(r["бэктест_итог_%_те_же_дни"], 2)}</td>'
        f'<td>{"1, закроется в 23:45" if r["открыто"] else "—"}</td></tr>')

fwd_amb_rows = []
for k, (_, r) in enumerate(fa.iterrows()):
    fwd_amb_rows.append(
        f'<tr><th scope="row"><i class="sw s{k}"></i>{e(r["модель"])}</th>'
        f'<td>{int(r["сделок"])}<small> · {int(r["живых"])} живых</small></td>'
        f'<td>{pc(r["на_сделку_было_%"], 3)}</td><td>{pc(r["на_сделку_%"], 3)}</td>'
        f'<td>{pc(r["до_издержек_%"], 3)}</td><td>{pc(r["живые_на_сделку_%"], 3)}</td>'
        f'<td class="sep">{pc(r["журнал_на_сделку_%"], 3)}</td><td>{pc(r["бэктест_на_сделку_%"], 3)}</td>'
        f'<td class="sep">{int(r["1контракт_сделок"])}</td><td>{pc(r["1контракт_итог_%"], 2)}</td></tr>')

# по дням форварда
day_cols = [c for c in fdl.columns if c.startswith("РАССВЕТ")] + \
           [f"ЗАСАДА {n}" for n in names]
fdd = fdl[day_cols]
head = "".join(f'<th scope="col">{e(short(c) if c.startswith("РАССВЕТ") else c.replace("ЗАСАДА ", "", 1) if c != "ЗАСАДА ЗАСАДА" else "ЗАСАДА")}</th>' for c in day_cols)
body = []
for d, row in fdd.iterrows():
    body.append(f'<tr><th scope="row">{d[8:10]}.{d[5:7]}</th>' + "".join(
        f'<td>{pc(v, 2) if not (isinstance(v, float) and math.isnan(v)) else "<span class=na>·</span>"}</td>' for v in row) + "</tr>")
body.append('<tr class="tot"><th scope="row">итого</th>' + "".join(f"<td>{pc(fdd[c].sum(), 2)}</td>" for c in day_cols) + "</tr>")

# ключевые числа
def g(m, col):
    return sm[sm["модель"] == m].iloc[0][col]


best = dawn[~dawn["модель"].str.startswith("  ")].sort_values("sharpe", ascending=False).iloc[0]
period = f'{dawn.iloc[0]["с"][8:10]}.{dawn.iloc[0]["с"][5:7]}.{dawn.iloc[0]["с"][:4]} – {dawn.iloc[0]["по"][8:10]}.{dawn.iloc[0]["по"][5:7]}.{dawn.iloc[0]["по"][:4]}'

tpl = (Path(__file__).parent / "report_template.html").read_text(encoding="utf-8")
out = (tpl
       .replace("{{PERIOD}}", period)
       .replace("{{DAWN_ROWS}}", "\n".join(dawn_rows))
       .replace("{{CARDS}}", "\n".join(cards))
       .replace("{{AMB_ROWS}}", "\n".join(amb_rows))
       .replace("{{AMB_CHART}}", multi([f"ЗАСАДА {n}" for n in names]))
       .replace("{{FWD_DAWN}}", "\n".join(fwd_dawn_rows))
       .replace("{{FWD_AMB}}", "\n".join(fwd_amb_rows))
       .replace("{{DAY_HEAD}}", head)
       .replace("{{DAY_BODY}}", "\n".join(body))
       .replace("{{COCOA_MAIN}}", pc(g("РАССВЕТ / какао", "итог_%"), 1, cls=False))
       .replace("{{COCOA_MAIN_SH}}", num(g("РАССВЕТ / какао", "sharpe")))
       .replace("{{HYB}}", pc(g("РАССВЕТ ГИБРИД / кофе", "итог_%"), 1, cls=False))
       .replace("{{HYB_SH}}", num(g("РАССВЕТ ГИБРИД / кофе", "sharpe")))
       .replace("{{AMB_BEST}}", pc(g("ПО ШКАЛЕ (один контракт)", "на_сделку_%"), 3, cls=False))
       .replace("{{AMB_GROSS}}", pc(g("ЗАСАДА (все циклы)", "до_издержек_%"), 3, cls=False)))
assert "{{" not in out, out[out.index("{{"):][:60]
HEAD = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
"""
out = HEAD + out.replace("<main>", "</head>\n<body>\n<main>", 1) + "\n</body>\n</html>\n"
OUT.write_text(out, encoding="utf-8")
print(OUT, len(out))
