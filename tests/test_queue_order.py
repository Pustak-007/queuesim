"""Fills under the three queue models (docs/engine.md, "Queue models and ordering of fills")."""

from __future__ import annotations

import random
from collections import Counter

from queuesim.engine import Engine
from queuesim.generate import Action, market, run_schedule, schedule
from queuesim.reference import ReferenceEngine
from queuesim.spec import ASK, BID, FILL, LEVEL, REJECT, TRADE, Config, Reason

CENT = 10_000


def filled(engine_class, model: int, events, actions) -> tuple[Counter, list]:
    engine = engine_class(Config(tick=CENT, queue_model=model, fee_rate=10_000), events)
    out = run_schedule(engine, actions)
    sizes: Counter = Counter()
    for m in out:
        if m[1] == FILL:
            sizes[m[2]] += m[4]
    return sizes, out


def test_fills_are_ordered_for_fixed_schedules() -> None:
    strict = Counter()
    for seed in range(600):
        rng = random.Random(seed)
        events = market(rng, 250, calm=seed % 2 == 0)
        prices = sorted(e[3] for e in events if e[1] == LEVEL)
        middle = prices[len(prices) // 2]
        actions = schedule(rng, events, 40, split=middle, bad=False)
        runs = [filled(Engine, model, events, actions) for model in (0, 1, 2)]
        for _, out in runs:
            assert not [m for m in out if m[1] == REJECT and m[3] == Reason.SELF_CROSS]
        pessimistic, pro_rata, optimistic = (sizes for sizes, _ in runs)
        for order_id in {a.order_id for a in actions}:
            assert pessimistic[order_id] <= pro_rata[order_id] <= optimistic[order_id], (seed, order_id)
            strict["pess < pro rata"] += pessimistic[order_id] < pro_rata[order_id]
            strict["pro rata < opt"] += pro_rata[order_id] < optimistic[order_id]
    # the statement is not empty on these runs (59 and 112 orders when written)
    assert strict["pess < pro rata"] >= 30 and strict["pro rata < opt"] >= 30, strict


def test_ordering_fails_after_a_self_cross_refusal() -> None:
    """The case of docs/engine.md: order 1 (an ask at 0.60) is filled only under the optimistic
    model, so there order 2 is accepted and takes one share of the others' ask; under the
    pessimistic model order 2 is refused, and order 3 then finds one share more."""
    events = [
        (0, LEVEL, ASK, 60 * CENT, 10),
        (0, LEVEL, BID, 40 * CENT, 10),
        (2, LEVEL, ASK, 60 * CENT, 20),
        (3, LEVEL, ASK, 60 * CENT, 10),
        (4, TRADE, BID, 60 * CENT, 1),
        (20, LEVEL, BID, 40 * CENT, 11),
    ]
    actions = [
        Action(1, "place", 1, ASK, 60 * CENT, 1),
        Action(5, "place", 2, BID, 60 * CENT, 1),
        Action(6, "cancel", 1),
        Action(7, "place", 3, BID, 60 * CENT, 9),
    ]
    for engine_class in (ReferenceEngine, Engine):
        pessimistic, out = filled(engine_class, 0, events, actions)
        optimistic, _ = filled(engine_class, 2, events, actions)
        assert [m[3] for m in out if m[1] == REJECT] == [Reason.SELF_CROSS]
        assert (pessimistic[1], optimistic[1]) == (0, 1)
        assert (pessimistic[3], optimistic[3]) == (9, 8)  # the later order gets less when optimistic
