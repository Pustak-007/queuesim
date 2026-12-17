"""The C++ quoting strategy of the benchmark and its Python twin send the same orders, on both
engines, so the benchmark's C++-only numbers describe the same work as the checked runs."""

import random

import pytest

from queuesim.engine import Engine
from queuesim.generate import QuoteAtTouch, market, run_reacting
from queuesim.reference import ReferenceEngine
from queuesim.spec import FILL, Config


@pytest.mark.parametrize("seed", range(12))
def test_twins_agree(seed: int) -> None:
    rng = random.Random(seed)
    events = market(rng, 2_000, calm=seed % 2 == 0)
    config = Config(
        tick=10_000,
        feed_latency=seed % 3,
        order_latency=seed % 4,
        cancel_latency=seed % 2,
        queue_model=seed % 3,
        fee_rate=10_000,
    )
    count, _, array = Engine(config, events).run_quoting(10, collect=True)
    fast = run_reacting(Engine(config, events), QuoteAtTouch(10))
    slow = run_reacting(ReferenceEngine(config, events), QuoteAtTouch(10))
    assert [tuple(row) for row in array.tolist()] == fast == slow
    assert count == len(fast)
    assert sum(m[1] == FILL for m in fast) > 0  # the strategy trades (12,765 fills in the benchmark)
