"""Choose historical front contracts using only earlier calendar days."""
import pandas as pd


def causal_front_bars(bars):
    bars = bars.copy()
    bars['date'] = bars['begin'].dt.normalize()
    daily = bars.groupby(['date','secid'],as_index=False).volume.sum()
    fronts = []
    for day in sorted(daily.date.unique()):
        prior = daily[(daily.date < day) & (daily.date >= day-pd.Timedelta(days=3))]
        volume = prior.groupby('secid').volume.sum().sort_index()
        if not volume.empty and volume.max() > 0:
            fronts.append({'date':day,'secid':volume.idxmax()})
    if not fronts:
        return bars.iloc[:0]
    return bars.merge(pd.DataFrame(fronts),on=['date','secid']).sort_values('begin').reset_index(drop=True)
