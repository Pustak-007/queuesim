from datetime import UTC, datetime, timedelta, timezone

import pytest

from queuesim.period import TEST_RUN_FROM, TEST_START, TestPeriodClosed, before_cut, check_period


def test_development_period_is_open() -> None:
    check_period(datetime(2026, 12, 17, 23, 59, tzinfo=UTC))
    check_period(TEST_START)  # a period may end exactly at the cut


def test_reading_past_the_cut_is_refused() -> None:
    with pytest.raises(TestPeriodClosed):
        check_period(TEST_START + timedelta(microseconds=1))
    # also after the other test may have run: without the explicit flag it stays closed. (Without
    # `now`, this test passed before 21 December for the wrong reason, as a planted error showed.)
    with pytest.raises(TestPeriodClosed):
        check_period(TEST_START + timedelta(microseconds=1), now=TEST_RUN_FROM + timedelta(days=30))
    hong_kong = timezone(timedelta(hours=8))
    with pytest.raises(TestPeriodClosed):  # 08:01 in Hong Kong is 00:01 UTC
        check_period(datetime(2026, 12, 18, 8, 1, tzinfo=hong_kong))


def test_asking_explicitly_is_not_enough_before_the_other_test() -> None:
    later = datetime(2026, 12, 19, tzinfo=UTC)
    with pytest.raises(TestPeriodClosed):
        check_period(later, after_test_start=True, now=TEST_RUN_FROM - timedelta(seconds=1))
    check_period(later, after_test_start=True, now=TEST_RUN_FROM)


def test_times_without_zone_are_refused() -> None:
    with pytest.raises(ValueError):
        check_period(datetime(2026, 12, 17, 12, 0))


def test_records_are_cut() -> None:
    cut = int(TEST_START.timestamp()) * 1_000_000_000
    assert before_cut(cut - 1)
    assert not before_cut(cut)
