"""Спецификации контрактов и модель издержек по каждому инструменту.

  какао  COCOA : котировка руб/кг,        лот 10 кг,     шаг 0.1   = 1.00 руб
  кофе   COFFEE: котировка USD за фунт,   лот 10 фунтов, шаг 0.001 = 0.86 руб

ОТКУДА ВЗЯТЫ ИЗДЕРЖКИ
---------------------
Раньше здесь стояла сумма по тарифам: Финам 0.45 руб за контракт плюс биржевой
сбор 0.01320% от номинала для тейкера. Проверка по реальному счёту
(scripts/fee_reality.py: 20 дней, где торговалось только какао, 10 812
контрактов, средняя цена 495.9) дала 2.082 руб за сторону - в 1.89 раза
дороже. Значит брокерская часть заметно больше документированной; разложить
сумму на брокера и биржу через API нельзя, отчёт даёт одну строку.

Поэтому за основу берём ЗАМЕР, а не тариф.

ПРО МЕЙКЕРА ДАННЫХ НЕТ. Все сделки в истории счёта ручные, по рынку, поэтому
замер описывает только тейкера. На срочном рынке Мосбиржи биржевой сбор
асимметричен (пассивная заявка его не платит), но доходит ли асимметрия до
клиента Финама - неизвестно. По умолчанию считаем, что НЕ доходит: модель
должна ошибаться в сторону дороговизны, а не наоборот. Живой тест с одной
настоящей лимитной заявкой закроет вопрос.
"""

from __future__ import annotations

from dataclasses import dataclass

# Замер по счёту: 2.082 руб за сторону при номинале 4 959 руб.
OBSERVED_SIDE_PCT = 2.082 / 4959.0        # 0.0420% номинала

# Ставка тейкера по тарифам биржи - ровно та часть, которую мейкер НЕ платит,
# если асимметрия доходит до клиента.
TAKER_RATE = 0.0132 / 100

# Переключатель: подтверждена ли скидка мейкеру живым тестом.
MAKER_REBATE_CONFIRMED = False


@dataclass(frozen=True)
class Spec:
    asset: str
    name: str
    prefix: str            # префикс тикера: COCOA -> CC, COFFEE -> KC
    point_value: float     # руб на контракт за 1.0 единицы котировки
    tick: float            # минимальный шаг цены в единицах котировки
    margin: float          # ГО на контракт, руб (повышенная категория)

    @property
    def tick_value(self) -> float:
        return self.tick * self.point_value

    def notional(self, price: float) -> float:
        return price * self.point_value

    def side_cost(self, price: float, maker: bool = False) -> float:
        """Издержки одной стороны сделки, руб/контракт, без спреда."""
        cost = self.notional(price) * OBSERVED_SIDE_PCT
        if maker and MAKER_REBATE_CONFIRMED:
            cost -= self.notional(price) * TAKER_RATE
        return max(cost, 0.0)

    def cost_rt(self, price: float, maker_in: bool = False,
                maker_out: bool = False) -> float:
        """Издержки на круг. Спред считается ОДИН раз за круг, а не два:
        покупка по ask и продажа по bid стоит относительно середины ровно
        один тик. Пассивная сторона спред не платит."""
        crossings = (0 if maker_in else 0.5) + (0 if maker_out else 0.5)
        return (self.side_cost(price, maker_in) + self.side_cost(price, maker_out)
                + crossings * self.tick_value)

    def cost_pct(self, price: float, maker_in: bool = False,
                 maker_out: bool = False) -> float:
        return self.cost_rt(price, maker_in, maker_out) / self.notional(price) * 100


SPECS = {
    "COCOA": Spec("COCOA", "какао", "CC",
                  point_value=10.0, tick=0.1, margin=1339.0),
    "COFFEE": Spec("COFFEE", "кофе", "KC",
                   point_value=861.91, tick=0.001, margin=791.0),
    # Апельсиновый сок добавлен 20.09.2026: на нём подтвердился механизм
    # "гасим всплеск, пока ICE закрыта" (scripts/research_other.py).
    # Стоимость шага и ГО - по данным ISS на 20.09.2026, они плавают с курсом.
    "ORANGE": Spec("ORANGE", "сок", "OJ",
                   point_value=8419.75, tick=0.001, margin=2489.0),
}


if __name__ == "__main__":
    import sys
    print(f"замер: {OBSERVED_SIDE_PCT * 100:.4f}% номинала за сторону   "
          f"скидка мейкеру подтверждена: {MAKER_REBATE_CONFIRMED}\n")
    print(f"{'актив':>8} {'цена':>8} {'номинал':>10} {'агрессивно':>12} "
          f"{'пассив вход':>13} {'полностью пассив':>18}")
    print("-" * 74)
    for code, price in (("COCOA", 513.0), ("COFFEE", 2.970)):
        s = SPECS[code]
        print(f"{code:>8} {price:>8.3f} {s.notional(price):>9,.0f}₽ "
              f"{s.cost_rt(price):>11.2f}₽ {s.cost_rt(price, maker_in=True):>12.2f}₽ "
              f"{s.cost_rt(price, True, True):>17.2f}₽")
    print("\nв процентах от номинала (их вычитаем из доходностей):")
    for code, price in (("COCOA", 513.0), ("COFFEE", 2.970)):
        s = SPECS[code]
        print(f"{code:>8} агрессивно {s.cost_pct(price):.4f}%   "
              f"полностью пассивно {s.cost_pct(price, True, True):.4f}%")
