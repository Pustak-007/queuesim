"""From quotes to orders (docs/replay-rule.md, section 2)."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from queuesim import model as M
from queuesim import paper_mc as mc
from queuesim.hjb import Solution, quotes_at, solve
from queuesim.quoting import Moves, Quoter, Sizing, optimal_any_q, targets
from queuesim.spec import ASK, BID, LEVEL, TRADE, Config

SMALL = M.Params(A0=20.0, A1=30.0, Q=30, Delta=10)
SIZE = Sizing(delta_lots=1_000, bound_lots=3_000)
NAN = math.nan


@pytest.fixture(scope="module")
def small() -> Solution:
    return solve(SMALL, 200, 80)


def test_quotes_are_rounded_away_from_the_middle() -> None:
    assert targets(0.4979, 0.5121, 0, True, 10_000, SIZE) == ((490_000, 1_000), (520_000, 1_000))
    assert targets(0.4979, 0.5121, 0, True, 1_000, SIZE) == ((497_000, 1_000), (513_000, 1_000))
    # on the grid up to float noise: stays
    assert targets(0.49 + 1e-12, 0.51 - 1e-12, 0, True, 10_000, SIZE) == ((490_000, 1_000), (510_000, 1_000))


def test_nearest_rounding_is_the_variant() -> None:
    assert targets(0.4979, 0.5121, 0, True, 10_000, SIZE, away=False) == ((500_000, 1_000), (510_000, 1_000))


def test_no_quote_no_order_and_prices_stay_inside() -> None:
    assert targets(NAN, NAN, 0, True, 10_000, SIZE) == (None, None)
    assert targets(0.004, 0.9995, 0, True, 10_000, SIZE) == (None, (990_000, 1_000))
    assert targets(0.0, 1.0, 0, True, 10_000, SIZE) == (None, (990_000, 1_000))


def test_a_quote_that_would_cross_the_others_moves_one_tick_inside() -> None:
    moves = Moves()
    out = targets(0.52, 0.53, 0, True, 10_000, SIZE, best=(500_000, 510_000), moves=moves)
    assert out == ((500_000, 1_000), (530_000, 1_000)) and moves.inside == 1
    out = targets(0.45, 0.47, 0, True, 10_000, SIZE, best=(480_000, 490_000), moves=moves)
    assert out == ((450_000, 1_000), (490_000, 1_000)) and moves.inside == 2


def test_sizes_follow_the_room_for_bounded_policies() -> None:
    assert targets(0.4, 0.6, 2_500, True, 10_000, SIZE) == ((400_000, 500), (600_000, 1_000))
    assert targets(0.4, 0.6, -3_000, True, 10_000, SIZE) == ((400_000, 1_000), None)
    assert targets(0.4, 0.6, 5_000, False, 10_000, SIZE) == ((400_000, 1_000), (600_000, 1_000))
    bridge = Sizing(delta_lots=1_000, bound_lots=3_000, bridge=True)
    assert targets(0.4, 0.6, 1_000, True, 10_000, bridge) == ((400_000, 2_000), (600_000, 4_000))
    assert targets(0.4, 0.6, 1_000, False, 10_000, bridge)[0] == (400_000, bridge.unbounded_lots)


def test_optimal_quotes_equal_the_monte_carlo_on_the_grid_and_lie_between_levels_off_it(
    small: Solution,
) -> None:
    rng = np.random.default_rng(3)
    p = rng.uniform(0.01, 0.99, 200)
    q = rng.integers(-3, 4, 200) * 10.0
    for n in (0, 77, 199):
        a = mc.optimal(small).quote(n, n / 200, p, q)
        b = optimal_any_q(small).quote(n, n / 200, p, q)
        assert np.array_equal(a[0], b[0], equal_nan=True) and np.array_equal(a[1], b[1], equal_nan=True)
    pol = optimal_any_q(small)
    lo, mid, hi = (pol.quote(50, 0.25, p, np.full(200, x)) for x in (-10.0, -6.0, 0.0))
    for side in (0, 1):  # quotes fall with inventory; a point between two levels lies between them
        assert np.all(mid[side] <= lo[side] + 1e-12) and np.all(mid[side] >= hi[side] - 1e-12)
    # as hjb.quotes_at with V linear in q (exact maximiser off, same quote grid)
    ref_b, ref_a = quotes_at(small, 0.25, p, q=[-6.0])
    assert np.allclose(mid[0], ref_b[:, 0], atol=1e-12) and np.allclose(mid[1], ref_a[:, 0], atol=1e-12)
    no_bid = pol.quote(50, 0.25, p, np.full(200, 25.0))
    assert np.all(np.isnan(no_bid[0])) and not np.any(np.isnan(no_bid[1]))


def test_off_grid_inventory_beyond_the_bound_is_refused(small: Solution) -> None:
    with pytest.raises(ValueError):
        optimal_any_q(small).quote(0, 0.0, np.array([0.5]), np.array([31.0]))


def _book(rng: random.Random, n: int) -> list[tuple[int, int, int, int, int]]:
    events = [(0, LEVEL, BID, 480_000, 5_000), (0, LEVEL, ASK, 520_000, 5_000)]
    t = 0
    for _ in range(n):
        t += rng.choice((1, 2, 5))
        if rng.random() < 0.4:
            side = rng.choice((BID, ASK))
            price = rng.choice((470_000, 480_000, 490_000) if side == ASK else (510_000, 520_000, 530_000))
            events.append((t, TRADE, side, price, rng.randint(100, 3_000)))
        else:
            side = rng.choice((BID, ASK))
            price = rng.choice((470_000, 480_000, 490_000) if side == BID else (510_000, 520_000, 530_000))
            events.append((t, LEVEL, side, price, rng.randint(0, 6_000)))
    return events


@pytest.mark.parametrize("latency", [0, 3])
def test_one_order_per_side_and_the_account_equals_the_engines(engine_class, latency: int) -> None:
    rng = random.Random(latency + 11)
    cfg = Config(tick=10_000, feed_latency=latency, order_latency=latency, cancel_latency=latency)
    eng = engine_class(cfg, _book(rng, 3_000))
    qt = Quoter(eng)
    reached = {"replaced": 0, "fills": 0, "partial": 0}
    while (m := eng.next()) is not None:
        before = len(qt.fills)
        qt.hear(m)
        if len(qt.fills) > before and qt.fills[-1].size < 1_000:
            reached["partial"] += 1
        if rng.random() < 0.3:
            side = rng.choice((BID, ASK))
            price = rng.choice((470_000, 480_000, 490_000) if side == BID else (510_000, 520_000, 530_000))
            if qt.sides[side].order_id:
                reached["replaced"] += 1
            qt.want(side, (price, 1_000))
        for side in (BID, ASK):
            assert sum(1 for o in eng.orders() if o[1] == side) <= 1
    cash, position = eng.account()[:2]
    assert (cash, position) == (qt.cash, qt.position)
    reached["fills"] = len(qt.fills)
    assert min(reached.values()) > 10, reached  # the run reached replacements, fills and partial fills


def test_after_a_complete_fill_the_old_target_is_not_sent_again(engine_class) -> None:
    eng = engine_class(Config(tick=10_000), [(0, LEVEL, ASK, 520_000, 100), (5, TRADE, ASK, 480_000, 10_000)])
    qt = Quoter(eng)
    eng.next()
    qt.want(BID, (480_000, 1_000))
    while (m := eng.next()) is not None:
        qt.hear(m)
    assert qt.position == 1_000 and qt.counts["orders"] == 1 and qt.wanted[BID] is None
