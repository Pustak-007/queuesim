"""Units, codes and the fee rule shared by both engines (docs/engine.md).

Integers only. Time in nanoseconds, prices in millionths of a dollar, sizes in lots of 0.01 share,
cash in 1e-8 dollars (= price times size), rates in millionths.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

ONE = 1_000_000  # a price of one dollar
LOTS_PER_SHARE = 100
CASH_PER_SHARE = ONE * LOTS_PER_SHARE  # cash units of one share at one dollar
FEE_STEP = 1_000  # fees are charged in steps of 0.00001 dollar = 1,000 cash units

BID, ASK = 0, 1
LEVEL, TRADE, SETTLE = 0, 1, 2  # kinds of market events
PESSIMISTIC, PRO_RATA, OPTIMISTIC = 0, 1, 2  # queue models

# Kinds of messages that reach the strategy.
MARKET, ACK, REJECT, FILL, CANCELED, CANCEL_REJECT, TIMER = range(7)


class Reason(IntEnum):
    """Why the venue refused an order."""

    CLOSED = 1
    BAD_SIDE = 2
    BAD_PRICE = 3
    BAD_SIZE = 4
    DUPLICATE_ID = 5
    SELF_CROSS = 6
    WOULD_TAKE = 7


class WhyCanceled(IntEnum):
    ASKED = 0  # the strategy cancelled it
    TOOK = 1  # rest of an order that crossed on arrival (such orders never rest)
    CROSSED = 2  # rest of a resting order that the others' book crossed (rule C)
    SETTLED = 3


@dataclass(frozen=True)
class Config:
    tick: int = 1_000  # 0.001 dollar
    feed_latency: int = 0  # ns from the venue to the strategy: market data and reports
    order_latency: int = 0  # ns from the strategy to the venue for new orders
    cancel_latency: int = 0  # ns from the strategy to the venue for cancels
    queue_model: int = PESSIMISTIC
    fee_rate: int = 0  # taker fee r in millionths: fee = r p (1 - p) per share
    rebate_rate: int = 0  # share of the taker's fee paid to the maker, in millionths

    def __post_init__(self) -> None:
        if not 0 < self.tick < ONE or ONE % self.tick != 0:
            raise ValueError(f"tick {self.tick}")
        if min(self.feed_latency, self.order_latency, self.cancel_latency) < 0:
            raise ValueError("negative latency")
        if self.queue_model not in (PESSIMISTIC, PRO_RATA, OPTIMISTIC):
            raise ValueError(f"queue model {self.queue_model}")
        if not 0 <= self.fee_rate <= ONE or not 0 <= self.rebate_rate <= ONE:
            raise ValueError("rates are millionths between 0 and 1")


def taker_fee(rate: int, price: int, size: int) -> int:
    """Fee in cash units for one fill, r p (1 - p) per share, rounded up to 0.00001 dollar.

    In cash units the exact fee is rate * price * (ONE - price) * size / 10**12; one step is 1,000 units.
    """
    exact = rate * price * (ONE - price) * size
    return -(-exact // 10**15) * FEE_STEP


def maker_rebate(rate: int, rebate_rate: int, price: int, size: int) -> int:
    """The maker's share of the fee its fill cost the taker, rounded down to a cash unit."""
    return rebate_rate * taker_fee(rate, price, size) // ONE


def check_events(config: Config, events: Sequence[Sequence[int]]) -> None:
    """Market events are (time, kind, side, price, size); for SETTLE, size is the outcome."""
    last = 0
    for i, e in enumerate(events):
        if len(e) != 5:
            raise ValueError(f"event {i}: five fields expected")
        time, kind, side, price, size = e
        if time < last:
            raise ValueError(f"event {i}: time goes back")
        last = time
        if kind == SETTLE:
            if (side, price) != (0, 0) or size not in (0, 1) or i != len(events) - 1:
                raise ValueError(f"event {i}: settlement must be last, with outcome 0 or 1")
            continue
        if kind not in (LEVEL, TRADE) or side not in (BID, ASK):
            raise ValueError(f"event {i}: kind or side")
        if not 0 < price < ONE or price % config.tick != 0:
            raise ValueError(f"event {i}: price {price}")
        if size < 0 or (kind == TRADE and size == 0):
            raise ValueError(f"event {i}: size {size}")
