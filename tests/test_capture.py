"""Reading the capture (queuesim.capture): the cut, and eventbook's books passed on to the adapter.

Needs eventbook; the feed test uses eventbook's own model of the venue (its tests folder, next to this
repository), so it is skipped where that is not at hand.
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import pytest

pytest.importorskip("eventbook")

from eventbook.rawlog import Kind, SegmentWriter, Source

from queuesim.adapter import Adapter
from queuesim.capture import Feed, ns_of, segments
from queuesim.period import TEST_START, TestPeriodClosed
from queuesim.spec import ASK, BID, LEVEL, TRADE

VENUE_TESTS = Path(__file__).resolve().parents[2] / "eventbook" / "tests"


def test_an_end_after_the_cut_is_refused_before_anything_is_opened(tmp_path: Path) -> None:
    with pytest.raises(TestPeriodClosed):
        next(segments(tmp_path / "does-not-exist", TEST_START + timedelta(seconds=1)))


def test_records_at_or_after_the_cut_and_kalshi_records_are_left_out(tmp_path: Path) -> None:
    cut = ns_of(TEST_START)
    w = SegmentWriter(tmp_path, 1)
    w.append(Kind.FRAME, Source.POLYMARKET_WS, b"a", wall_ns=cut - 2 * 10**9, mono_ns=1)
    w.append(Kind.REST, Source.KALSHI_REST, b"k", wall_ns=cut - 10**9, mono_ns=2)
    w.append(Kind.FRAME, Source.POLYMARKET_WS, b"b", wall_ns=cut, mono_ns=3)
    w.rotate()
    w.append(Kind.FRAME, Source.POLYMARKET_WS, b"c", wall_ns=cut + 10**9, mono_ns=4)
    w.close()
    later = sorted(tmp_path.glob("*.seg.zst"))[-1]
    later.write_bytes(b"not a segment")  # would raise if it were opened
    got = [r.payload for _, records in segments(tmp_path, TEST_START) for r in records]
    assert got == [b"a"]


@pytest.mark.skipif(not VENUE_TESTS.exists(), reason="eventbook's venue model is not at hand")
def test_feed_hands_the_venue_book_and_its_trades_to_the_adapter() -> None:
    sys.path.insert(0, str(VENUE_TESTS))
    from venue_model import YES, Tape, VenueModel, segment_entry  # type: ignore[import-not-found]

    venue = VenueModel(3)
    tape = Tape()
    for message in venue.first_frame():
        tape.frame(message)
    taken = venue.change(forced=[("SELL", 45, 8)])  # 12 offered at 0.45 before: 4 were bought
    tape.frame(  # the trade comes first, stamped like the change that follows it
        {
            "event_type": "last_trade_price",
            "market": "0xabc",
            "asset_id": YES,
            "price": "0.45",
            "side": "BUY",
            "size": "4",
            "timestamp": str(venue.ms),
            "transaction_hash": "",
            "fee_rate_bps": "0",
        }
    )
    tape.frame(taken)
    for _ in range(40):
        tape.frame(venue.change(count=2))
    adapter = Adapter(10_000)
    feed = Feed({YES: adapter})
    feed.segment(segment_entry(), tape.records)
    adapter.finish()
    trades = [e for e in adapter.events if e[1] == TRADE]
    assert trades == [(trades[0][0], TRADE, BID, 450_000, 400)]  # a buyer, 4 shares
    assert adapter.counts["trades_without_level_in_group"] == 0
    assert any(e[1] == LEVEL for e in adapter.events)
    book = {(BID, p * 10_000): s * 100 for p, s in venue.bids.items()}
    book |= {(ASK, p * 10_000): s * 100 for p, s in venue.asks.items()}
    assert adapter.book == book  # the adapter's picture is the venue's YES book
    assert feed.counts.get("best_mismatch", 0) == 0
