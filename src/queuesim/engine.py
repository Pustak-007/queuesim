"""The C++ engine behind the same interface as the reference engine."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from queuesim import _core  # type: ignore[attr-defined]
from queuesim.spec import Config, check_events

Message = tuple[int, int, int, int, int, int, int]


def _core_config(config: Config) -> _core.Config:
    c = _core.Config()
    for name in ("tick", "feed_latency", "order_latency", "cancel_latency", "queue_model"):
        setattr(c, name, getattr(config, name))
    c.fee_rate, c.rebate_rate = config.fee_rate, config.rebate_rate
    return c


def as_array(events: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    """Market events as an (n, 5) array of int64."""
    out = np.ascontiguousarray(np.asarray(events, dtype=np.int64).reshape(-1, 5))
    return out


class Engine:
    """Runs the venue in C++. A strategy calls next() and reacts with place, cancel and timer.

    orders(), depth() and account() are there for tests; a strategy must work from its messages.
    """

    def __init__(
        self, config: Config, events: Sequence[Sequence[int]] | np.ndarray, readable_errors: bool = True
    ) -> None:
        """The core checks the events itself (and refuses bad ones); the Python check before it only
        gives readable errors, at a cost that matters when thousands of short engines are made."""
        array = as_array(events)
        if readable_errors and len(array) < 100_000:
            check_events(config, array.tolist())  # the same checks, with readable errors
        self.config = config
        self._core = _core.Engine(_core_config(config), array)

    @property
    def now(self) -> int:
        return int(self._core.now)

    def next(self) -> Message | None:
        return self._core.next()  # type: ignore[no-any-return]

    def place(self, order_id: int, side: int, price: int, size: int, post_only: bool = False) -> None:
        self._core.place(order_id, side, price, size, post_only)

    def cancel(self, order_id: int) -> None:
        self._core.cancel(order_id)

    def timer(self, at: int, timer_id: int) -> None:
        self._core.timer(at, timer_id)  # the core refuses a time in the past (ValueError)

    def run(self) -> tuple[int, int]:
        """Runs to the end with a strategy that does nothing: (messages, FNV-1a hash of their bytes)."""
        n, h = self._core.run()
        return int(n), int(h)

    def run_quoting(self, size: int, collect: bool = False) -> tuple[int, int, np.ndarray]:
        """Runs to the end with the C++ twin of generate.QuoteAtTouch: (messages, FNV-1a hash, and
        with `collect` the messages as an (n, 7) array)."""
        n, h, messages = self._core.run_quoting(self.config.tick, size, collect)
        return int(n), int(h), messages

    def orders(self) -> list[tuple[int, int, int, int, int]]:
        return [tuple(o) for o in self._core.orders()]  # type: ignore[misc]

    def depth(self, side: int, price: int) -> int:
        return int(self._core.depth(side, price))

    def account(self) -> tuple[int, int, int, int, int, int, int]:
        return tuple(self._core.account())  # type: ignore[return-value]

    @property
    def clock_went_back(self) -> bool:
        return bool(self._core.clock_went_back)
