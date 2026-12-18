"""Captured book facts of one token to engine events (docs/replay-rule.md, section 4.3).

Input are plain facts in the order the recorder received them (`Book`, `Change`, `Trade`, `Lost`), so that
everything here can be tested on invented streams; `queuesim.capture` makes them from eventbook's checked
books. Output are engine events with absolute times (nanoseconds since 1970), the gaps, and counts.

**Trades before the book change.** The engine's rule T expects a trade before the LEVEL that takes it off
the book; otherwise the drop counts as a cancel and the trade takes the queue a second time. The venue
stamps a trade and its book change with the same millisecond, so facts are grouped by venue time: the
group is held back until a fact with another venue time arrives, and then its trades go out before its
levels, each kind in the order received. A trade that arrives after its group has gone out cannot be put
back; it goes out at once and is counted as late.

**Time.** Changes and trades carry the venue's millisecond. Snapshots and losses have no usable venue
time (a first snapshot carries the time of the book's last change, perhaps hours ago), so they get the
time of receipt; a book resent while ours is known that changes nothing leaves the clock alone (its receipt
time runs ahead of the venue times that follow). The stream must not go back: an earlier time is raised
to the last one and counted.

**Sizes.** Millionths of a share to lots of 0.01 share, rounded to the nearest lot (halves up); a positive
size that would round to zero becomes one lot, so that a level never disappears by rounding.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from queuesim.spec import ASK, BID, LEVEL, TRADE

MICRO_PER_LOT = 10_000  # a lot is 0.01 share = 10,000 millionths
MS = 1_000_000

Levels = tuple[tuple[int, int], ...]  # (price, size), both in millionths


@dataclass(frozen=True, slots=True)
class Book:
    """A trusted full book; the token's book is known from now on."""

    recv_ns: int
    bids: Levels
    asks: Levels


@dataclass(frozen=True, slots=True)
class Change:
    recv_ns: int
    venue_ms: int
    side: int  # BID or ASK
    price: int
    size: int  # new total size at the price, millionths of a share; 0 removes it


@dataclass(frozen=True, slots=True)
class Trade:
    recv_ns: int
    venue_ms: int
    side: int  # the aggressor's side: BID for a buyer
    price: int
    size: int


@dataclass(frozen=True, slots=True)
class Lost:
    """The book is no longer trusted (a gap begins)."""

    recv_ns: int


Fact = Book | Change | Trade | Lost
Event = tuple[int, int, int, int, int]  # absolute ns, kind, side, price, lots


def to_lots(micro: int) -> int:
    """Millionths of a share to lots, to the nearest (halves up); positive stays positive."""
    if micro <= 0:
        return 0
    return max(1, (micro + MICRO_PER_LOT // 2) // MICRO_PER_LOT)


@dataclass
class Adapter:
    """Facts of one token, in the order received, to engine events. Call `finish` at the end."""

    tick: int
    events: list[Event] = field(default_factory=list)
    gaps: list[tuple[int, int]] = field(default_factory=list)  # [start, end) ns; end -1 while open
    counts: Counter[str] = field(default_factory=Counter)
    _book: dict[tuple[int, int], int] = field(default_factory=dict)  # (side, price) -> lots
    _known: bool = False
    _group_ms: int | None = None
    _group: list[Change | Trade] = field(default_factory=list)
    _last_ns: int = 0
    _released_ms: int = -1  # venue time of the last group sent out

    def feed(self, fact: Fact) -> None:
        if isinstance(fact, Change | Trade):
            if not self._known:
                self.counts["facts_without_book"] += 1
                return
            if (
                isinstance(fact, Trade)
                and fact.venue_ms != self._group_ms
                and fact.venue_ms <= self._released_ms
            ):
                # Its group (or a later one) has gone out already: it cannot go before its book change.
                self.counts["trades_late"] += 1
                self._emit_trade(fact)
                return
            if self._group_ms is not None and fact.venue_ms != self._group_ms:
                self._release()
            self._group_ms = fact.venue_ms
            self._group.append(fact)
            return
        self._release()
        if isinstance(fact, Lost):
            if self._known:
                self._known = False
                self.gaps.append((self._time(fact.recv_ns), -1))
                self.counts["gaps"] += 1
            return
        self._snapshot(fact)

    def finish(self) -> None:
        self._release()

    # -- output --------------------------------------------------------------------------------

    def _time(self, ns: int) -> int:
        if ns < self._last_ns:
            self.counts["time_raised"] += 1
            ns = self._last_ns
        self._last_ns = ns
        return ns

    def _on_tick(self, price: int) -> bool:
        if price % self.tick or not 0 < price < 1_000_000:
            self.counts["price_off_tick"] += 1
            return False
        return True

    def _emit_level(self, ns: int, side: int, price: int, micro: int) -> None:
        if not self._on_tick(price):
            return
        lots = to_lots(micro)
        if micro and micro % MICRO_PER_LOT:
            self.counts["level_sizes_rounded"] += 1
        if self._book.get((side, price), 0) == lots:
            self.counts["levels_unchanged_in_lots"] += 1
            return
        if lots:
            self._book[(side, price)] = lots
        else:
            self._book.pop((side, price), None)
        self.events.append((self._time(ns), LEVEL, side, price, lots))

    def _emit_trade(self, fact: Trade) -> None:
        if not self._on_tick(fact.price):
            return
        lots = to_lots(fact.size)
        if fact.size % MICRO_PER_LOT:
            self.counts["trade_sizes_rounded"] += 1
        passive = ASK if fact.side == BID else BID
        left = self._book.get((passive, fact.price), 0) - lots
        if left > 0:  # the engine takes the size off the level too; keep the same picture
            self._book[(passive, fact.price)] = left
        else:
            self._book.pop((passive, fact.price), None)
        self.counts["trades"] += 1
        self.events.append((self._time(fact.venue_ms * MS), TRADE, fact.side, fact.price, lots))

    def _release(self) -> None:
        if self._group_ms is None:
            return
        trades = [f for f in self._group if isinstance(f, Trade)]
        levels = [f for f in self._group if isinstance(f, Change)]
        seen: set[tuple[int, int]] = set()
        for f in self._group:  # receipt order: was a traded level's change received before the trade?
            if isinstance(f, Change):
                seen.add((f.side, f.price))
            else:
                passive = ASK if f.side == BID else BID
                if (passive, f.price) in seen:
                    self.counts["trades_reordered"] += 1
        changed = {(f.side, f.price) for f in levels}
        for f in trades:
            passive = ASK if f.side == BID else BID
            if (passive, f.price) not in changed:
                self.counts["trades_without_level_in_group"] += 1
        for f in trades:
            self._emit_trade(f)
        for c in levels:
            self._emit_level(c.venue_ms * MS, c.side, c.price, c.size)
        self._released_ms = self._group_ms
        self._group_ms = None
        self._group = []

    def _snapshot(self, fact: Book) -> None:
        """A trusted book replaces ours by differences, at the time of receipt. The venue also sends
        books now and then while ours is known; one that changes nothing must not move the clock (its
        receipt time runs ahead of the venue's times of the changes that follow)."""
        new: dict[tuple[int, int], int] = {}
        for side, levels in ((BID, fact.bids), (ASK, fact.asks)):
            for price, micro in levels:
                if micro > 0 and self._on_tick(price):
                    new[(side, price)] = to_lots(micro)
        if self._known:
            self.counts["snapshots_while_known"] += 1
        gone = sorted(set(self._book) - set(new))
        changed = sorted(key for key in new if self._book.get(key) != new[key])
        closes = bool(self.gaps) and self.gaps[-1][1] == -1
        if gone or changed or closes:
            ns = self._time(fact.recv_ns)
            if self._known and (gone or changed):
                self.counts["snapshots_that_changed_a_known_book"] += 1
            # Removals first, so that a new level never meets an old crossing one of the other side.
            for key in gone:
                self._emit_level(ns, key[0], key[1], 0)
            for key in changed:
                self._emit_level(ns, key[0], key[1], new[key] * MICRO_PER_LOT)
            if closes:
                self.gaps[-1] = (self.gaps[-1][0], ns)
        self._known = True
        self.counts["snapshots"] += 1

    @property
    def book(self) -> dict[tuple[int, int], int]:
        """The others' book (lots) after everything sent out so far."""
        return dict(self._book)


@dataclass
class Episode:
    """Engine events of one episode, times relative to its start: the book at the start as LEVEL events
    at time 0, then the events up to the end plus the tail. Gaps are clipped to the episode."""

    events: list[Event]
    gaps: list[tuple[int, int]]
    end: int  # T, relative ns
    last: int  # time of the last event the engine gets


def cut_episode(events: list[Event], gaps: list[tuple[int, int]], start: int, end: int, tail: int) -> Episode:
    """The episode [start, end) with `tail` ns of events after it. Events at `start` belong to it."""
    book: dict[tuple[int, int], int] = {}
    out: list[Event] = []
    for t, kind, side, price, size in events:
        if t < start:
            if kind == LEVEL:
                if size:
                    book[(side, price)] = size
                else:
                    book.pop((side, price), None)
            else:
                left = book.get((1 - side, price), 0) - size
                if left > 0:
                    book[(1 - side, price)] = left
                else:
                    book.pop((1 - side, price), None)
            continue
        if t > end + tail:
            break
        out.append((t - start, kind, side, price, size))
    opening = [(0, LEVEL, s, p, n) for (s, p), n in sorted(book.items()) if s == BID]
    opening += [(0, LEVEL, s, p, n) for (s, p), n in sorted(book.items()) if s == ASK]
    clipped = []
    for a, b in gaps:
        b = end + tail + 1 if b == -1 else b
        if b <= start or a >= end + tail:
            continue
        clipped.append((max(a, start) - start, min(b, end + tail + 1) - start))
    last = out[-1][0] if out else 0
    return Episode(opening + out, clipped, end - start, last)
