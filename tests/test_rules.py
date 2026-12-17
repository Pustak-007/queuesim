"""Each rule of docs/engine.md on a small case computed by hand, in both engines."""

from __future__ import annotations

from fractions import Fraction
from math import ceil

import pytest
from hypothesis import given
from hypothesis import strategies as st

from queuesim import _core
from queuesim.generate import Action, run_schedule
from queuesim.spec import (
    ACK,
    ASK,
    BID,
    CANCELED,
    FILL,
    LEVEL,
    ONE,
    OPTIMISTIC,
    PESSIMISTIC,
    PRO_RATA,
    REJECT,
    SETTLE,
    TRADE,
    Config,
    Reason,
    WhyCanceled,
    maker_rebate,
    taker_fee,
)

CENT = 10_000


def p(cents: float) -> int:
    return round(cents * CENT)


def reports(messages, kind):
    return [m[2:] for m in messages if m[1] == kind]


def place(t, order_id, side, price, size, post_only=False):
    return Action(t, "place", order_id, side, price, size, post_only)


# ---- fees ----


def test_fee_of_one_share_at_one_half() -> None:
    # 0.01 * 0.5 * 0.5 = 0.0025 dollars = 250,000 units of 1e-8 dollars
    assert taker_fee(10_000, p(50), 100) == 250_000


def test_fee_is_rounded_up_to_a_step() -> None:
    # 0.01 * 0.001 * 0.999 = 0.00000999 dollars a share: one step of 0.00001 dollars
    assert taker_fee(10_000, 1_000, 100) == 1_000
    assert taker_fee(10_000, 1_000, 1) == 1_000
    assert taker_fee(0, p(50), 100) == 0


@given(st.integers(0, ONE), st.integers(1, ONE - 1), st.integers(1, 10**10), st.integers(0, ONE))
def test_fee_formula(rate: int, price: int, size: int, rebate_rate: int) -> None:
    exact = Fraction(rate, ONE) * Fraction(price, ONE) * Fraction(ONE - price, ONE) * Fraction(size, 100)
    fee = taker_fee(rate, price, size)
    assert fee == ceil(exact / Fraction(1, 100_000)) * 1_000  # cash units of 1e-8 dollars
    assert fee == taker_fee(rate, ONE - price, size)  # the same for the NO side
    assert fee == _core.taker_fee(rate, price, size)
    rebate = maker_rebate(rate, rebate_rate, price, size)
    assert rebate == rebate_rate * fee // ONE == _core.maker_rebate(rate, rebate_rate, price, size)
    assert 0 <= rebate <= fee


# ---- queue models (rule L) ----

QUEUE_EVENTS = [
    (0, LEVEL, ASK, p(60), 10),
    (0, LEVEL, BID, p(40), 10),
    (2, LEVEL, ASK, p(60), 20),  # others join behind the own ask
    (3, LEVEL, ASK, p(60), 10),  # and 10 are cancelled
    (4, TRADE, BID, p(60), 7),  # a buyer takes 7 at 0.60
    (9, SETTLE, 0, 0, 1),
]


@pytest.mark.parametrize(
    ("model", "ahead", "filled"), [(PESSIMISTIC, 10, 0), (PRO_RATA, 5, 2), (OPTIMISTIC, 0, 5)]
)
def test_queue_models(engine_class, model: int, ahead: int, filled: int) -> None:
    seen = {}

    def watch(engine, m):
        if m[0] == 3:  # after the cancel at time 3, before the trade
            seen["ahead"] = engine.orders()[0][4]

    engine = engine_class(Config(tick=CENT, queue_model=model), QUEUE_EVENTS)
    out = run_schedule(engine, [place(1, 1, ASK, p(60), 5)], watch)
    assert seen["ahead"] == ahead  # pro rata: 10 - floor(10 * 10 / 20) = 5
    assert sum(f[2] for f in reports(out, FILL)) == filled  # 7 - ahead, at most 5
    assert engine.account()[1] == 0  # settled
    assert engine.account()[0] == p(60) * filled - p(100) * filled  # sold at 0.60, paid 1 each


def test_growth_joins_behind(engine_class) -> None:
    events = [(0, LEVEL, BID, p(50), 10), (2, LEVEL, BID, p(50), 50), (3, TRADE, ASK, p(50), 12)]
    engine = engine_class(Config(tick=CENT, queue_model=OPTIMISTIC), events)
    out = run_schedule(engine, [place(1, 1, BID, p(50), 5)])
    assert [f[2] for f in reports(out, FILL)] == [2]  # 12 - 10 in front


# ---- trades (rule T) ----


def test_trade_through_a_better_own_price(engine_class) -> None:
    events = [(0, LEVEL, BID, p(50), 5), (2, TRADE, ASK, p(49), 3)]
    engine = engine_class(Config(tick=CENT), events)
    out = run_schedule(engine, [place(1, 1, BID, p(50), 10)])
    assert reports(out, FILL) == [(1, p(50), 3, 0, 1)]  # all 3, at its own price, as maker


def test_two_own_orders_share_a_trade_in_time_order(engine_class) -> None:
    events = [(0, LEVEL, BID, p(50), 4), (3, TRADE, ASK, p(50), 10)]
    engine = engine_class(Config(tick=CENT), events)
    out = run_schedule(engine, [place(1, 1, BID, p(50), 3), place(2, 2, BID, p(50), 5)])
    # 4 others first, then order 1 gets 3, then order 2 the last 3 of 10
    assert [(f[0], f[2]) for f in reports(out, FILL)] == [(1, 3), (2, 3)]


# ---- crossing (rule C) and newer levels ----


def test_crossed_own_order_is_filled_then_cancelled(engine_class) -> None:
    events = [(0, LEVEL, ASK, p(60), 10), (2, LEVEL, BID, p(56), 4)]
    engine = engine_class(Config(tick=CENT), events)
    out = run_schedule(engine, [place(1, 1, ASK, p(55), 10)])
    assert reports(out, FILL) == [(1, p(55), 4, 0, 1)]
    assert reports(out, CANCELED) == [(1, 6, WhyCanceled.CROSSED, 0, 0)]


def test_newer_level_removes_the_levels_it_crosses(engine_class) -> None:
    events = [
        (0, LEVEL, ASK, p(55), 1),
        (0, LEVEL, ASK, p(60), 2),
        (0, LEVEL, ASK, p(65), 3),
        (1, LEVEL, BID, p(60), 4),
    ]
    engine = engine_class(Config(tick=CENT), events)
    while engine.next() is not None:
        pass
    assert [engine.depth(ASK, p(c)) for c in (55, 60, 65)] == [0, 0, 3]
    assert engine.depth(BID, p(60)) == 4


# ---- arrivals (rule A) ----


def test_crossing_order_takes_levels_and_the_rest_is_cancelled(engine_class) -> None:
    events = [(0, LEVEL, ASK, p(50), 3), (0, LEVEL, ASK, p(51), 4), (0, LEVEL, ASK, p(53), 10)]
    config = Config(tick=CENT, fee_rate=10_000)
    engine = engine_class(config, events)
    out = run_schedule(engine, [place(1, 1, BID, p(52), 10)])
    assert reports(out, FILL) == [
        (1, p(50), 3, taker_fee(10_000, p(50), 3), 0),
        (1, p(51), 4, taker_fee(10_000, p(51), 4), 0),
    ]
    assert reports(out, CANCELED) == [(1, 3, WhyCanceled.TOOK, 0, 0)]
    assert engine.depth(ASK, p(50)) == engine.depth(ASK, p(51)) == 0
    assert engine.orders() == []
    fees = taker_fee(10_000, p(50), 3) + taker_fee(10_000, p(51), 4)
    assert engine.account()[:3] == (-(p(50) * 3 + p(51) * 4) - fees, 7, fees)


@pytest.mark.parametrize(
    ("order", "reason"),
    [
        ((BID, p(50), 0, False), Reason.BAD_SIZE),
        ((BID, 0, 5, False), Reason.BAD_PRICE),
        ((BID, ONE, 5, False), Reason.BAD_PRICE),
        ((BID, p(50) + 1, 5, False), Reason.BAD_PRICE),
        ((2, p(50), 5, False), Reason.BAD_SIDE),
        ((BID, p(60), 5, True), Reason.WOULD_TAKE),
        ((BID, p(70), 5, False), Reason.SELF_CROSS),  # crosses the own ask at 0.70
    ],
)
def test_refusals(engine_class, order, reason) -> None:
    events = [(0, LEVEL, ASK, p(60), 10), (0, LEVEL, BID, p(40), 10)]
    engine = engine_class(Config(tick=CENT), events)
    side, price, size, post_only = order
    out = run_schedule(engine, [place(1, 1, ASK, p(70), 1), place(2, 2, side, price, size, post_only)])
    assert reports(out, REJECT) == [(2, reason, 0, 0, 0)]


def test_used_ids_are_refused_even_after_a_refusal(engine_class) -> None:
    engine = engine_class(Config(tick=CENT), [(0, LEVEL, BID, p(40), 10)])
    out = run_schedule(engine, [place(1, 7, BID, p(40), 0), place(2, 7, BID, p(40), 5)])
    assert reports(out, REJECT) == [(7, Reason.BAD_SIZE, 0, 0, 0), (7, Reason.DUPLICATE_ID, 0, 0, 0)]


# ---- settlement (rule S) ----


@pytest.mark.parametrize("outcome", [0, 1])
def test_settlement(engine_class, outcome: int) -> None:
    events = [(0, LEVEL, ASK, p(30), 10), (5, SETTLE, 0, 0, outcome)]
    engine = engine_class(Config(tick=CENT), events)
    out = run_schedule(
        engine, [place(1, 1, BID, p(30), 4), place(2, 2, BID, p(20), 6), place(6, 3, BID, p(20), 1)]
    )
    assert reports(out, CANCELED)[-1] == (2, 6, WhyCanceled.SETTLED, 0, 0)
    assert reports(out, REJECT) == [(3, Reason.CLOSED, 0, 0, 0)]
    assert engine.account()[:2] == (-p(30) * 4 + outcome * ONE * 4, 0)
    assert sum(engine.account()[i] for i in (0, 4, 6)) == 0


def test_rebate_goes_to_the_maker(engine_class) -> None:
    events = [(0, LEVEL, BID, p(50), 0), (2, TRADE, ASK, p(50), 100)]
    config = Config(tick=CENT, fee_rate=10_000, rebate_rate=250_000)
    engine = engine_class(config, events)
    out = run_schedule(engine, [place(1, 1, BID, p(50), 100)])
    fee = taker_fee(10_000, p(50), 100)
    assert reports(out, FILL) == [(1, p(50), 100, -fee // 4, 1)]
    cash, _, fees, rebates, others, _, venue = engine.account()
    assert (cash, fees, rebates, others, venue) == (
        -p(50) * 100 + fee // 4,
        0,
        fee // 4,
        p(50) * 100 - fee,
        fee - fee // 4,
    )


# ---- bad input ----


BAD_EVENTS = [
    [(5, LEVEL, BID, p(50), 1), (4, LEVEL, BID, p(50), 2)],  # time goes back
    [(0, SETTLE, 0, 0, 1), (1, LEVEL, BID, p(50), 1)],  # settlement not last
    [(0, SETTLE, 0, 0, 2)],  # outcome
    [(0, LEVEL, BID, p(50) + 1, 1)],  # off the tick
    [(0, LEVEL, BID, ONE, 1)],
    [(0, TRADE, BID, p(50), 0)],  # empty trade
    [(0, LEVEL, BID, p(50), -1)],
    [(0, LEVEL, 2, p(50), 1)],
    [(0, 3, BID, p(50), 1)],
    [(0, LEVEL, BID, 0, 1)],
    [(0, SETTLE, 1, 0, 1)],
    [(0, SETTLE, 0, 5, 1)],
]


@pytest.mark.parametrize("events", BAD_EVENTS)
def test_bad_events_are_refused(engine_class, events) -> None:
    with pytest.raises(ValueError):
        engine_class(Config(tick=CENT), events)


@pytest.mark.parametrize("events", BAD_EVENTS)
def test_bad_events_are_refused_by_the_core_itself(events) -> None:
    """The wrapper checks in Python first; the core must refuse the same streams on its own."""
    import numpy as np

    from queuesim.engine import _core_config

    config = _core_config(Config(tick=CENT))
    array = np.array(events, dtype=np.int64)
    assert _core.first_bad_event(config, array) == len(events) - 1 or events[0][1] == SETTLE
    assert _core.first_bad_event(config, array) >= 0
    with pytest.raises(ValueError):
        _core.Engine(config, array)


def test_good_events_pass_the_core() -> None:
    import numpy as np

    from queuesim.engine import _core_config

    good = [(0, LEVEL, BID, p(1), 0), (0, TRADE, ASK, p(99), 1), (0, SETTLE, 0, 0, 0)]
    assert _core.first_bad_event(_core_config(Config(tick=CENT)), np.array(good, dtype=np.int64)) == -1


def test_ack_carries_the_order(engine_class) -> None:
    engine = engine_class(Config(tick=CENT), [(0, LEVEL, BID, p(40), 1)])
    out = run_schedule(engine, [place(0, 3, BID, p(30), 2, True)])
    assert reports(out, ACK) == [(3, BID, p(30), 2, 1)]
