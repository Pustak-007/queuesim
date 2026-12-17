# The engine's rules

Both engines follow these rules: `cpp/include/queuesim/engine.hpp` (fast) and
`src/queuesim/reference.py` (slow, written to be read). Tests demand the same messages from both, byte
for byte.

## Units (integers only)

| quantity | unit |
|---|---|
| time | nanosecond |
| price | millionth of a dollar, `0 < p < 1,000,000`, a multiple of the tick |
| size | lot of 0.01 share (the venue's smallest size step) |
| cash | 1e-8 dollar, so that price times size is cash |
| fee and rebate rates | millionths |

## What goes in

Market events `(time, kind, side, price, size)` in non-decreasing time, from data or from a generator:

- **LEVEL**: the other traders now rest `size` on `side` at `price` (0 removes the level).
- **TRADE**: an aggressor on `side` traded `size` at `price` against the other side's level.
- **SETTLE**: the contract pays `size` (0 or 1) per share. It must be the last event.

The strategy sends, at the time of the last message it received (its clock):

- `place(id, side, price, size, post_only)`: reaches the venue one *order latency* later;
- `cancel(id)`: reaches the venue one *cancel latency* later;
- `timer(at, id)`: a TIMER message at time `at`.

## What comes out

Messages `(time, kind, f1..f5)`. Every market event reaches the strategy one *feed latency* after its
time, unchanged (kind MARKET). Every report of the venue reaches it one feed latency after the venue made
it: ACK, REJECT(reason), FILL(id, price, size, net fee, maker), CANCELED(id, remaining, why),
CANCEL_REJECT(id). Net fee is the fee paid, or minus the rebate received.

## Strict clock

Internal events are handled in the order of the key `(time, class, number, part)`. Classes: market
event 0, arrival at the venue of an order or cancel 1, message to the strategy 2, timer 3. `number` is
the index of the market event or the sending number of the order; `part` numbers the messages one venue
step makes. So at one instant the venue first applies the market, then the orders that arrive, and the
strategy hears of it last. The strategy's clock is the time of its last message; it sees nothing else of
the venue. Tests fail if a message arrives before its time plus the latency or if the clock goes back.

## Rules of the venue

**L (level).** If others' size at a level falls without a trade, someone cancelled. Which part was in front
of an own order at that level is unknown, so the queue model decides (`ahead` = others in front, `old` and
`new` the sizes, `gone = old - new`):

- pessimistic: `ahead = min(ahead, new)`: cancels come from behind first, so they never help;
- pro rata: `ahead = min(ahead - floor(ahead * gone / old), new)`;
- optimistic: `ahead = max(0, ahead - gone)`: cancels come from the front first.

Growth of a level joins behind. A positive LEVEL removes every opposite level it crosses (the newer
message wins), so the others' book is never crossed.

**T (trade).** A TRADE takes `size` off the passive level. Own orders on the passive side at that price or
better are filled in priority (best price, then time of arrival): an own order at the trade price gets
`size - ahead - taken`, one at a better price gets `size - taken` (the levels before it were swept),
where `taken` is what own orders before it got, capped by what is left of it. Afterwards `ahead` falls
by `size`. Own fills do not take size away from others: the printed trade is what reached each place in
the queue in the world without us. This favours us slightly when we would have taken part of a trade that
in fact went to someone behind us; the other choice would need the identity of each order.

**C (cross).** After a LEVEL, own resting orders that the others' book crosses (an own ask at or below the
others' best bid, or an own bid at or above their best ask) are filled at their own price as makers, from
the crossing depth, best own order first; what is left of them is cancelled (why = CROSSED). In the world
without us that depth arrived as an order that would have met ours first; after it is used up, the rest
of our order would sit in a book that the data no longer describe, so it is taken out. The strategy can
send it again.

**A (arrival).** An order is refused if the contract is settled, the side, price (tick, range) or size is
wrong, the id was used before, it would cross an own resting order (no trades with oneself), or it is
post-only and would cross the others' book. An order that crosses takes the others' levels from the best
up to its price, as taker, and the rest is cancelled (why = TOOK): orders that cross never rest, because a
rest would sit inside levels that the data will soon restore. The taken size is removed from the local
book until the next LEVEL message for that level. An order that does not cross rests behind everything
at its price: `ahead` = others' size there.

**F (fees).** A taker pays `ceil(r p (1 - p) size / 0.00001 dollar) * 0.00001 dollar` per fill (r =
fee rate), the venue's formula with its rounding per fill. A maker pays nothing and gets `rebate rate`
times the fee that the taker paid on that fill, rounded down to a cash unit. On the venue the rebate is
paid later from a pool shared by all makers of the market; paying it at once and in full is an upper
bound. Run with rebate rate 0 for the other bound.

**S (settlement).** All own resting orders are cancelled (why = SETTLED); orders that arrive later are
refused (CLOSED). Positions are paid at 0 or 1.

## Accounts and what must always hold

Three accounts: ours, the other traders' (the counterparty of every own fill) and the venue's (fees
received minus rebates paid). Cash sums to zero over the three and shares sum to zero over the first two,
after every step. `ahead` of an own order never grows and never exceeds others' size at its level. The
others' book is never crossed, and after each step no own resting order crosses it.

## Queue models and ordering of fills

Claim: for a fixed schedule of orders and cancels that does not react to fills, and in which no order is
refused for crossing an own order, every order's filled size is at least as large under the optimistic
model as under pro rata, and under pro rata at least as large as under the pessimistic model.

Why: compare two runs by `(ahead, remaining)` of every order. Each queue update is monotone in `ahead`,
and the three maps are ordered: for `a <= old`, `max(0, a - gone) <= ceil(a new / old) <= min(a, new)`
(the pro rata map equals `ceil(a new / old)`). In a trade, an own order gets
`clamp(size - front, 0, remaining)`, where its front is the others in front of it plus what is left of
the own orders before it; a smaller front and a smaller remaining leave a smaller remaining. Rule C
cancels what is left in both runs. So "everything in front is smaller" carries over from step to step.

Where it stops: an order refused as SELF_CROSS in one run but accepted in the other (because the resting
own order was filled earlier in that run) changes the others' book or the queue for later orders, and a
later order can then get less under the optimistic model; `tests/test_queue_order.py` builds such a case.
A strategy that reacts to its fills sends different orders under different models, so for it no
ordering of fills or profits follows; the models then give a range of outcomes, not bounds.

## Cost

The C++ engine keeps the others' book as one array per side indexed by price, so a level update costs
O(1) unless the best level empties (then a scan to the next level). Own orders are a plain vector in
arrival order: each market event costs time in proportion to the number of own resting orders, which
suits a quoting strategy with a few orders and not one that leaves thousands behind.
