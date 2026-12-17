"""The C++ engine against the reference, step by step, on random streams and strategies.

Both run side by side; after every message the messages, own orders (with their queue positions) and
accounts must be equal. The runs are counted, so that a stream generator that stops reaching the rules
makes the test fail instead of passing quietly.
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

from queuesim.engine import Engine
from queuesim.generate import Action, Reacting, market, run_schedule, schedule
from queuesim.reference import ReferenceEngine
from queuesim.spec import (
    ASK,
    BID,
    CANCEL_REJECT,
    CANCELED,
    FILL,
    LEVEL,
    REJECT,
    TRADE,
    Config,
    Reason,
    WhyCanceled,
)

RUNS = 400


def random_config(rng: random.Random, model: int) -> Config:
    return Config(
        tick=rng.choice((10_000, 10_000, 1_000)),
        feed_latency=rng.choice((0, 1, 3, 10)),
        order_latency=rng.choice((0, 1, 4, 10)),
        cancel_latency=rng.choice((0, 2, 4)),
        queue_model=model,
        fee_rate=rng.choice((0, 10_000, 50_000, 30_000)),
        rebate_rate=rng.choice((0, 250_000, 1_000_000)),
    )


def newer_levels_that_clear(events) -> int:
    """How many LEVEL events remove opposite levels that they cross (the newer message wins)."""
    book: dict[tuple[int, int], int] = {}
    count = 0
    for _, kind, side, price, size in events:
        if kind == LEVEL:
            crossed = [(s, q) for (s, q) in book if s != side and (q <= price if side == BID else q >= price)]
            if size > 0 and crossed:
                count += 1
                for key in crossed:
                    del book[key]
            if size > 0:
                book[(side, price)] = size
            else:
                book.pop((side, price), None)
        elif kind == TRADE:
            passive = (ASK if side == BID else BID, price)
            book[passive] = book.get(passive, 0) - size
            if book[passive] <= 0:
                del book[passive]
    return count


def lockstep(config: Config, events, actions: list[Action] | None, seed: int, seen: Counter) -> None:
    """Runs both engines together, with a fixed schedule or with the reacting strategy."""
    engines = [ReferenceEngine(config, events), Engine(config, events)]
    strategies = [Reacting(seed, config.tick), Reacting(seed, config.tick)]
    by_time: dict[int, list[Action]] = {}
    for a in actions or []:
        by_time.setdefault(a.time, []).append(a)
    times = sorted(by_time)
    for e in engines:
        for k, t in enumerate(times):
            e.timer(t, k)
    while True:
        ref, fast = (e.next() for e in engines)
        assert ref == fast
        if ref is None:
            break
        assert engines[0].orders() == engines[1].orders()
        assert engines[0].account() == engines[1].account()
        assert engines[0].now == engines[1].now
        count(ref, seen, "fixed" if actions is not None else "reacting")
        for e, strategy in zip(engines, strategies, strict=True):
            if actions is None:
                strategy(e, ref)
            elif ref[1] == 6:  # TIMER
                for a in by_time[times[ref[2]]]:
                    if a.kind == "place":
                        e.place(a.order_id, a.side, a.price, a.size, a.post_only)
                    else:
                        e.cancel(a.order_id)
    assert engines[1].clock_went_back is False


def count(m, seen: Counter, driver: str) -> None:
    """Counts what a message shows was reached, in total and for each kind of driver, so that one
    driver cannot hide that the other stopped reaching a rule."""
    if m[1] == FILL:
        names = [
            "maker fill" if m[6] else "taker fill",
            "fee paid" if m[5] > 0 else "rebate" if m[5] < 0 else "free fill",
        ]
    elif m[1] == REJECT:
        names = [Reason(m[3]).name]
    elif m[1] == CANCELED:
        names = [WhyCanceled(m[4]).name]
    elif m[1] == CANCEL_REJECT:
        names = ["cancel rejected"]
    else:
        return
    for name in names:
        seen[name] += 1
        seen[(driver, name)] += 1


@pytest.mark.parametrize("model", [0, 1, 2])
def test_engines_agree_on_random_runs(model: int) -> None:
    seen: Counter = Counter()
    for seed in range(RUNS):
        rng = random.Random(seed * 3 + model)
        config = random_config(rng, model)
        events = market(rng, rng.randint(1, 250), tick=config.tick, settle=rng.random() < 0.8)
        seen["newer level clears"] += newer_levels_that_clear(events)
        if seed % 2:
            lockstep(config, events, schedule(rng, events, rng.randint(0, 50), config.tick), seed, seen)
        else:
            lockstep(config, events, None, seed, seen)
    # What the runs reached; each rule must be reached many times.
    for what in ("maker fill", "taker fill", "fee paid", "rebate", "free fill", "cancel rejected"):
        assert seen[what] >= 100, (what, seen)
    for reason in Reason:
        if reason != Reason.BAD_SIDE:  # the generators never send a wrong side; tested by hand
            assert seen[reason.name] >= 10, (reason, seen)
    for why in WhyCanceled:
        assert seen[why.name] >= 50, (why, seen)
    for driver in ("fixed", "reacting"):
        for what in ("maker fill", "taker fill", "ASKED", "CROSSED", "TOOK", "WOULD_TAKE", "cancel rejected"):
            assert seen[(driver, what)] >= 10, (driver, what, seen)
    # 465 to 473 a model when written, about 165 if the middle never jumps
    assert seen["newer level clears"] >= 300, seen


def test_queue_models_differ_on_these_runs() -> None:
    """The differential test is only worth something for the queue rules if the models give
    different queue positions on such runs; this counts, for each pair of models, the runs in which
    they differ at some step (20 to 25 of 60 when written)."""
    differ = Counter()
    for seed in range(60):
        rng = random.Random(seed)
        events = market(rng, 200)
        actions = schedule(random.Random(seed + 1), events, 30, bad=False)
        traces = []
        for model in (0, 1, 2):
            trace: list = []
            engine = Engine(Config(tick=10_000, queue_model=model), events)
            run_schedule(engine, actions, lambda e, m, trace=trace: trace.append(tuple(e.orders())))
            traces.append(trace)
        for a, b in ((0, 1), (1, 2), (0, 2)):
            differ[(a, b)] += traces[a] != traces[b]
    assert min(differ.values()) >= 15, differ
