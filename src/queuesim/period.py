"""The cut in time that keeps queuesim away from the test days of coherent-state-prices.

Captured prices from 2026-12-18 00:00 UTC on belong to the test period of another project, whose rule
was committed before that period began. Until that test has been run (not before 2026-12-21 00:00 UTC,
08:00 in Hong Kong), nothing here may read them, for any purpose. Development data: 2026-12-17 15:02 to
24:00 UTC. Every loader of captured data must call `check_period` before it opens a file and keep only
records for which `before_cut` holds.
"""

from __future__ import annotations

from datetime import UTC, datetime

DEVELOPMENT_START = datetime(2026, 12, 17, 15, 2, tzinfo=UTC)
TEST_START = datetime(2026, 12, 18, 0, 0, tzinfo=UTC)
TEST_RUN_FROM = datetime(2026, 12, 21, 0, 0, tzinfo=UTC)  # the other project's test may run from then


class TestPeriodClosed(Exception):  # noqa: N818
    __test__ = False  # not a test class for pytest
    """Raised instead of reading data that are not open yet."""


def _ns(moment: datetime) -> int:
    if moment.tzinfo is None:
        raise ValueError("times must carry a time zone")
    return int(moment.timestamp()) * 1_000_000_000 + moment.microsecond * 1_000


def check_period(end: datetime, after_test_start: bool = False, now: datetime | None = None) -> None:
    """Refuses a period that ends after the cut, unless asked explicitly and the other test may have run.
    The explicit flag alone is not enough: before TEST_RUN_FROM it is refused all the same."""
    if _ns(end) <= _ns(TEST_START):
        return
    if not after_test_start:
        raise TestPeriodClosed(f"reading past {TEST_START:%Y-%m-%d %H:%M} UTC is not allowed")
    if _ns(now or datetime.now(UTC)) < _ns(TEST_RUN_FROM):
        raise TestPeriodClosed("the test of coherent-state-prices has not been run yet")


def before_cut(wall_ns: int) -> bool:
    """Whether a record received at `wall_ns` (ns since 1970, UTC) is before the cut."""
    return wall_ns < _ns(TEST_START)
