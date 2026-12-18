"""Reads the development capture through eventbook's checked books (docs/replay-rule.md, sections 4.1-4.3).

Needs the `eventbook` package (installed from the sibling repository; not on PyPI). Two passes:

- `Survey` collects what the choice of markets needs: every Polymarket listing seen, and per token the
  time its book was trusted and the trades printed on it within a window;
- `Feed` sends the facts of the chosen tokens to their `Adapter`s.

Both run eventbook's `Checker`, which rebuilds every book and checks it against the venue's sequence
numbers, best prices and hash; where it stops trusting a book, a gap begins, until the next snapshot it
trusts. Kalshi records are skipped unread.

**The cut.** `segments` calls `check_period` with the end before it opens a file and keeps only records
with `before_cut`; nothing after 2026-12-18 00:00 UTC is read, whatever end is asked for.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eventbook.normalize import BID as EB_BID
from eventbook.normalize import LevelChange, MarketInfo, Snapshot
from eventbook.normalize import Trade as EbTrade
from eventbook.quality import Asset, Checker
from eventbook.rawlog import Record, SealedSegment, Source, load_segment, read_manifest, scan

from queuesim.adapter import Adapter, Book, Change, Lost, Trade
from queuesim.period import before_cut, check_period
from queuesim.spec import ASK, BID


def ns_of(moment: datetime) -> int:
    if moment.tzinfo is None:
        raise ValueError("a time without a time zone is ambiguous")
    return int(moment.timestamp()) * 1_000_000_000 + moment.microsecond * 1_000


def segments(raw: Path, end: datetime) -> Iterator[tuple[SealedSegment, list[Record]]]:
    """Sealed segments listed in the manifest, one in memory at a time, records before `end` and before
    the cut, Kalshi records left out."""
    check_period(end)
    end_ns = ns_of(end)
    manifest = read_manifest(raw)
    for name in sorted(manifest):
        entry = manifest[name]
        if entry.first_wall_ns is not None and (
            entry.first_wall_ns >= end_ns or not before_cut(entry.first_wall_ns)
        ):
            return
        records = scan(load_segment(raw / name, entry))[0]
        yield (
            entry,
            [
                r
                for r in records
                if r.wall_ns < end_ns and before_cut(r.wall_ns) and r.source != Source.KALSHI_REST
            ],
        )


@dataclass
class Listing:
    """What the choice of markets needs from the listings of one market."""

    tokens: tuple[str, ...]
    question: str = ""
    accepting_and_open: bool = True  # in every listing seen in the period
    end_dates: set[str] = field(default_factory=set)
    ticks: set[str] = field(default_factory=set)
    fee_rates: set[str] = field(default_factory=set)  # "0" when fees are off
    listings: int = 0


def listing_facts(body: str) -> tuple[bool, str, str, str, str]:
    """(accepting and not closed, endDate, tick, fee rate, question) from a Polymarket market's JSON."""
    market: dict[str, Any] = json.loads(body)
    ok = market.get("acceptingOrders") is True and market.get("closed") is False
    fee = "0"
    if market.get("feesEnabled"):
        schedule = market.get("feeSchedule") or {}
        if schedule.get("exponent") != 1:
            raise ValueError(f"unknown fee formula: {schedule}")
        fee = str(schedule["rate"])
    return (
        ok,
        str(market.get("endDate") or ""),
        str(market.get("orderPriceMinTickSize")),
        fee,
        str(market.get("question") or ""),
    )


class Survey(Checker):
    """Listings of every Polymarket market; per token, trusted time and trades within [start, end)."""

    def __init__(self, start: datetime, end: datetime) -> None:
        super().__init__()
        self.window = (ns_of(start), ns_of(end))
        self.listed: dict[str, Listing] = {}
        self.trusted_ns: dict[str, int] = {}
        self.trades_in_window: dict[str, int] = {}
        self._since: dict[str, int] = {}  # token -> when its book became trusted
        self._name: dict[int, str] = {}

    def _overlap(self, a: int, b: int) -> int:
        lo, hi = max(a, self.window[0]), min(b, self.window[1])
        return max(0, hi - lo)

    def _snapshot(self, event: Snapshot) -> None:
        asset = self.assets[event.asset]
        self._name[id(asset)] = event.asset
        was = asset.valid
        super()._snapshot(event)
        if asset.valid and not was:
            self._since[event.asset] = self._now_ns

    def _invalidate(self, asset: Asset, why: str, *, since: int | None = None) -> None:
        name = self._name.get(id(asset))
        if asset.valid and name is not None and name in self._since:
            start = self._since.pop(name)
            self.trusted_ns[name] = self.trusted_ns.get(name, 0) + self._overlap(start, self._now_ns)
        super()._invalidate(asset, why, since=since)

    def _trade(self, event: EbTrade) -> None:
        super()._trade(event)
        if self.window[0] <= self._now_ns < self.window[1]:
            self.trades_in_window[event.asset] = self.trades_in_window.get(event.asset, 0) + 1

    def _listing(self, event: MarketInfo) -> None:
        super()._listing(event)
        if event.venue != "polymarket" or not event.assets:
            return
        ok, end_date, tick, fee, question = listing_facts(event.body)
        entry = self.listed.setdefault(event.market, Listing(event.assets, question))
        if entry.tokens != event.assets:
            entry.accepting_and_open = False  # tokens changed: not one contract
        entry.accepting_and_open &= ok
        entry.end_dates.add(end_date)
        entry.ticks.add(tick)
        entry.fee_rates.add(fee)
        entry.listings += 1

    def close(self) -> None:
        """Counts the time of books still trusted at the end."""
        for name, start in list(self._since.items()):
            self.trusted_ns[name] = self.trusted_ns.get(name, 0) + self._overlap(start, self.window[1])
        self._since.clear()


class Feed(Checker):
    """Sends the facts of some tokens, as they come, to one `Adapter` each."""

    def __init__(self, adapters: Mapping[str, Adapter]) -> None:
        super().__init__()
        self.adapters = dict(adapters)
        self._name: dict[int, str] = {}

    def _snapshot(self, event: Snapshot) -> None:
        adapter = self.adapters.get(event.asset)
        if adapter is None:
            return super()._snapshot(event)
        asset = self.assets[event.asset]
        self._name[id(asset)] = event.asset
        known = asset.valid
        super()._snapshot(event)
        stale = known and (asset.epoch, asset.seq) != (event.epoch, event.seq)
        if asset.valid and not stale:
            adapter.feed(Book(self._now_ns, event.bids, event.asks))
        return None

    def _change(self, event: LevelChange) -> None:
        adapter = self.adapters.get(event.asset)
        if adapter is None:
            return super()._change(event)
        asset = self.assets[event.asset]
        known, before = asset.valid, (asset.epoch, asset.seq)
        super()._change(event)
        applied = event.seq is None or (asset.epoch, asset.seq) != before
        if known and asset.valid and applied:
            side = BID if event.side == EB_BID else ASK
            adapter.feed(Change(self._now_ns, event.venue_ms, side, event.price, event.size))
        return None

    def _trade(self, event: EbTrade) -> None:
        super()._trade(event)
        adapter = self.adapters.get(event.asset)
        if adapter is not None and self.assets[event.asset].valid:
            side = BID if event.side == EB_BID else ASK  # a buyer is the aggressor on BID
            adapter.feed(Trade(self._now_ns, event.venue_ms, side, event.price, event.size))

    def _invalidate(self, asset: Asset, why: str, *, since: int | None = None) -> None:
        name = self._name.get(id(asset))
        if asset.valid and name is not None and name in self.adapters:
            self.adapters[name].feed(Lost(self._now_ns))
        super()._invalidate(asset, why, since=since)


def run(checker: Checker, raw: Path, end: datetime) -> None:
    for entry, records in segments(raw, end):
        checker.segment(entry, records)


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(UTC)
