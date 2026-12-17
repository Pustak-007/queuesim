"""The strict clock: a strategy acts only on what has reached it, and its orders take time."""

from __future__ import annotations

import pytest

from queuesim.generate import Action, run_schedule
from queuesim.spec import ACK, ASK, BID, CANCEL_REJECT, FILL, LEVEL, MARKET, Config

CENT = 10_000


class BuyWhenCheap:
    """Buys as soon as it hears of an ask at 0.50. It cannot know that the ask is gone at time 100."""

    def __init__(self) -> None:
        self.sent = False

    def __call__(self, engine, m) -> None:
        cheap = m[1] == MARKET and m[2] == LEVEL and m[3] == ASK and m[4] == 50 * CENT and m[5] > 0
        if cheap and not self.sent:
            engine.place(1, BID, 50 * CENT, 10)
            self.sent = True


CHEAP_THEN_GONE = [
    (0, LEVEL, ASK, 50 * CENT, 10),
    (100, LEVEL, ASK, 50 * CENT, 0),
    (100, LEVEL, ASK, 70 * CENT, 10),
]


@pytest.mark.parametrize(
    ("feed", "order", "filled"),
    [
        (60, 50, False),  # hears at 60, the order arrives at 110: too late
        (40, 50, True),  # arrives at 90: in time
        (50, 50, False),  # arrives at 100, after the market event of the same time
        (0, 99, True),
    ],
)
def test_no_look_ahead(engine_class, feed: int, order: int, filled: bool) -> None:
    engine = engine_class(Config(tick=CENT, feed_latency=feed, order_latency=order), CHEAP_THEN_GONE)
    strategy = BuyWhenCheap()
    out = []
    while (m := engine.next()) is not None:
        out.append(m)
        strategy(engine, m)
    fills = [m for m in out if m[1] == FILL]
    assert bool(fills) is filled
    if filled:
        assert fills[0][0] == feed + order + feed  # heard at feed, arrived feed + order, reported back


def test_reports_take_the_feed_latency(engine_class) -> None:
    engine = engine_class(Config(tick=CENT, feed_latency=7, order_latency=5), [(0, LEVEL, BID, 40 * CENT, 1)])
    out = run_schedule(engine, [Action(20, "place", 1, BID, 30 * CENT, 1)])
    ack = next(m for m in out if m[1] == ACK)
    assert ack[0] == 20 + 5 + 7
    assert [m[0] for m in out if m[1] == MARKET] == [7]


def test_a_fast_cancel_can_overtake_its_order(engine_class) -> None:
    config = Config(tick=CENT, order_latency=10, cancel_latency=2)
    engine = engine_class(config, [(0, LEVEL, BID, 40 * CENT, 1), (50, LEVEL, BID, 40 * CENT, 2)])
    out = run_schedule(engine, [Action(5, "place", 1, BID, 30 * CENT, 1), Action(5, "cancel", 1)])
    kinds = [m[1] for m in out if m[1] in (ACK, CANCEL_REJECT)]
    assert kinds == [CANCEL_REJECT, ACK]
    assert engine.orders() == [(1, BID, 30 * CENT, 1, 0)]


def test_timers_cannot_be_set_in_the_past(engine_class) -> None:
    engine = engine_class(Config(tick=CENT, feed_latency=10), [(0, LEVEL, BID, 40 * CENT, 1)])
    engine.next()
    assert engine.now == 10
    with pytest.raises(ValueError):
        engine.timer(9, 0)
    engine.timer(10, 0)
