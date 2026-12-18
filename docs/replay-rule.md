# Rule for the replay study: the paper's policies on an order book

Written and committed on 2026-12-18 (session 013), before any code of this study existed and before any
profit, fill or markout of a policy on an order book (synthetic or captured) was computed. Nothing below
may change after the first such number exists, except under "Changes" at the end, with the date and the
reason; every run made after a change is counted as a variant, and the primary runs defined here stay
the primary results. Section numbers of the paper refer to arXiv:2607.17991v1 (Feil and Nendel).

## 0. What was looked at before this rule was written

Only the structure of the development capture (2026-12-17 15:02 to 24:00 UTC), by a throw-away script
that computed no price statistic and no profit: 89 sealed segments end before the cut; 10,786 trades
printed on 380 Polymarket tokens; 14,989,092 level changes; in 53 of the 10,786 trades a change of the
traded level with the same venue time was received before the trade (the "other way round" of the engine's
assumption); 141,656 level sizes and 2,406 trade sizes are not whole multiples of 0.01 share; ticks
0.001 (1,377 listings) and 0.01 (520); fee schedules `rate` 0.01 (1,289 listings) or 0.05 (10), each
with `rebateRate` 0.25 and `takerOnly`, or no fees (598); `orderMinSize` 5 everywhere; trades of a market
are printed on both of its tokens (pairs of tokens with equal numbers of level changes have nearly equal
numbers of trades). Kalshi records are not read (CLAUDE.md, open question to the owner).

The question (SPECS section 4): does the optimal policy of Feil and Nendel keep its advantage over the
myopic quoter when its fills come from an order book with queues, latency and fees? The paper's claim
(section 4.4, Table 2) is nearly the same mean PnL with much smaller risk (std, mean `|q_T|`, VaR, ES).

## 1. Policies (all with Table 1 of the paper, nothing fitted)

1. **Optimal**: the route-1 solution of `docs/reproduction-rule.md` at its chosen grid
   (`N_t = 2000`, `N_p = 800`, quote grid `M = 10^5`); quotes as in `paper_mc.optimal` (V linear in `p` and
   in `t` between kept times, then the solver's maximisation). Inventory off the `Delta` grid (only in part
   B, after partial fills): V linear in `q` between the two neighbouring levels, as `hjb.quotes_at` does.
2. **Myopic, unbounded**: maximisers at `z = 0`, no inventory bound (the paper's footnote 4).
3. **Myopic, bounded**: the same, withdrawn at the bound (the post-hoc variant (c) of session 012).
4. **Avellaneda-Stoikov**: as in `docs/reproduction-rule.md` section 7.

Bounded policies (1, 3, 4) never let `|q|` exceed `Q = 100` shares: no bid at `q >= Q`, no ask at `q <= -Q`,
and an order's size is cut to the room left (`Q - q` for a bid, `q + Q` for an ask).

## 2. From a quote to an order (both parts)

- **Tick**: the bid is rounded down and the ask up to the venue tick (away from the middle: the
  conservative choice; quotes get wider, never narrower). Then cut to `[tick, 1 - tick]`. A bid that
  rounds to 0 or less, or a NaN quote, means no order on that side.
- **Post-only, never crossing**: orders are post-only. If the rounded bid is at or above the others' best
  ask in the strategy's view (or the ask at or below their best bid), it is moved to one tick inside
  (best ask minus a tick, best bid plus a tick). Such moves are counted.
- **Size**: `Delta = 10` shares (1,000 lots), cut to the room for bounded policies; except the bridge
  configuration A0 (section 3.2), which uses the Monte Carlo's own convention.
- **One order per side.** When the target price or size of a side changes, the resting order is cancelled
  and a new one is sent only after the venue confirms the cancel (CANCELED) or reports the order filled;
  so there are never two orders on one side. A target that does not change leaves the order (and its place
  in the queue) alone.
- **When the strategy recomputes its quotes**: on every message it receives (market data, fills, cancels,
  timers) whose content changes `(t, p, q)`, with `t` read from its own clock. A timer every second (part B)
  or at every Monte Carlo step (part A) moves `t` forward when nothing else happens.

## 3. Part A: synthetic books driven by the paper's model

### 3.1 The world

The price follows the Monte Carlo of section 4.4 exactly as in `paper_mc.simulate`: `T = 1`, `N_t = 2000`
steps, `p0 = 1/2`, Euler in `p` projected on `[1e-3, 1 - 1e-3]`, seed `numpy.random.SeedSequence(20261218)`
with its children used as there (prices, outcome), the outcome `Y` drawn from the same uniform. `p` is
constant within a step. One model time unit is mapped to **one hour** (so a step is 1.8 s), the same
length as an episode of part B. The strategy observes `p` itself (as the paper's market maker does): the
value of step `n` reaches it one feed latency after the step begins, as a timer.

**The others' aggressive orders are the paper's intensities.** Within step `n` (open interval, nanosecond
times uniform), sell orders arrive as a Poisson process with rate `Lambda^b(t_n, p_n, c^b)`, each with a
limit `R` drawn from `P(R <= x) = Lambda^b(t_n, p_n, x) / Lambda^b(t_n, p_n, c^b)` for `x <= c^b`; buy orders
likewise with `Lambda^a` and `P(R >= x) = Lambda^a(x) / Lambda^a(c^a)`, `x >= c^a`. A sell order with limit
`R` meets every bid at or above `R`, so a bid at `pi <= c^b` is reached at rate `Lambda^b(pi)`: the paper's
fill intensity. The caps are `c^b = min(p_n + 0.05, 1 - 1e-3)` and `c^a = max(p_n - 0.05, 1e-3)`; every quote
beyond a cap is counted (there it would be filled too rarely); the count is reported and expected to be 0.
Each such order has size `Delta` (the paper's fills are `Delta` each). The stream does not depend on the
policy: all four policies meet the same others' orders on the same price path.

Printed to the engine (rule T of `docs/engine.md`): a sell order with limit `R` becomes a TRADE (aggressor
ASK) at `R` rounded **up** to the tick (a bid on the tick grid at or above `R` is at or above that price),
and a buy order a TRADE at `R` rounded down. Without a book of the others (A0, A1), this TRADE stands
for the order that, in the world without us, would have met nobody; the engine fills our order from it
by rule T, at our price, as a maker.

### 3.2 Configurations, each changing one thing

| name | tick | others' book | order size and re-quoting | latency | fees |
|---|---|---|---|---|---|
| A0 bridge | 1e-6 | none | the Monte Carlo's convention: quotes set once per step; one order a side of size `room x Delta` (bounded) or `10^4 Delta` (unbounded), so several fills per step at one price and the cut at the bound, as in `paper_mc` | 0 | 0 |
| A0' | 1e-6 | none | section 2: `Delta`-sized orders, re-quoted after every fill | 0 | 0 |
| A1 | 0.001, then 0.01 | none | as A0' | 0 | 0 |
| A2 | 0.01 | sweep book (3.3), three queue models | as A0' | 0 | 0 |
| A3 | 0.01 | sweep book, pro rata | as A0' | 100 ms, then 1 s (feed = order = cancel) | 0 |
| A4 | 0.01 | sweep book, pro rata | as A0' | 0 | fee rate 0.01, rebate 0.25 |

In A0 the queue model is optimistic (there is no queue). Policies with no inventory bound under A0' and
later use `Delta`-sized orders like the others.

**Bridge test (it can fail).** A0 must reproduce the Monte Carlo of session 012 on the same price paths and
outcomes (`paper_mc.simulate` with the same seed and number of paths), up to the tick of 1e-6 dollars and
the rounding of the limits: for each of the four policies, the differences in mean PnL, mean `|q_T|`,
mean number of fills and mean objective must each lie within 3 standard errors of the paired per-path
differences, and the difference in std PnL within 3 bootstrap standard errors (2,000 resamples). The fills
come from different random numbers in the two runs (the Monte Carlo draws Poisson counts, the engine sees
orders), so equality is in distribution, not path by path. If the bridge fails, the reason is found and
reported; nothing after it is reported as a result until it passes, and nothing is loosened.

### 3.3 The sweep book (A2 to A4)

Illustrative, not calibrated: the paper says nothing about the others' book, so this is one simple book
that adds a queue and nothing else. Its parameters are fixed here and not tuned.

- The others rest `D = 100` shares on each of the 10 ticks below `p_n` (bids: the highest tick strictly
  below `p_n` and the nine below it) and on the 10 ticks above `p_n` (asks). When `p` moves at a step,
  levels that leave the window are removed and new ones appear with `D` (LEVEL events at the start of the step).
- **Churn** (so that the queue models differ): at the start of each step, each level of the window is, with
  probability 0.2, set to `round(D (0.5 + U))` with `U` uniform on `[0, 1)` (so a cancel when it falls,
  growth behind us when it rises).
- A sell order with limit `R` at or below the others' best bid takes **all** of the others' depth on every
  level at or above `R` (one TRADE per level, best first, then LEVEL events at the next nanosecond refill
  those levels to `D`); one with `R` above their best bid meets nobody in the world without us and is
  dropped (it could only fill a bid of ours that improves on theirs: such quotes are counted). Buy orders
  likewise. So a bid of ours below the others' best is filled when an order sweeps through its level, and
  one at the level where an order stops only after the queue in front of it is gone.
- The rate of sell orders is that of section 3.1 with the cap `c^b` = the others' best bid; buy orders alike.

### 3.4 What is reported for part A

4,000 paths per configuration (the bridge uses the same 4,000 paths for both runs). For each configuration
and policy: mean PnL, std, mean `|q_T|`, VaR 5%, ES 5% (as in the reproduction rule), mean number of
fills, mean objective; and the decomposition of the mean PnL into **spread** (`sum over fills of
size x (p - price)` for buys, `size x (price - p)` for sells, with `p` the step's price), **inventory**
(`sum q dp`), **settlement** (`q_T (Y - p_T)`), and **fees** (rebates minus fees). Paired differences
optimal minus each other policy with 95% intervals (per-path differences, normal). Counts: quotes beyond
the caps, quotes better than the others' best, moves to one tick inside (section 2), fills cut at the bound.

## 4. Part B: replay of the development capture

### 4.1 Data and the cut

Only the development period, 2026-12-17 15:02 to 24:00 UTC. The loader calls `queuesim.period.check_period`
with the period's end before it opens a file and keeps only records for which `before_cut(wall_ns)` holds;
only sealed `*.seg.zst` files listed in the manifest are read; nothing is written in `data/raw`. Kalshi
records are skipped unread. Books are rebuilt and checked by eventbook's `Checker` (sequence numbers, the
venue's best prices and hash); where it stops trusting a book, a gap begins, and it ends at the next
snapshot it trusts.

### 4.2 Choice of contracts (fixed before any profit is computed)

A market enters if all of these hold, and every market that fails is counted with its first failed reason:
1. every listing of it seen in the period has `acceptingOrders` true and `closed` false, and its `endDate`
   is at or after 2026-12-18 00:00 UTC (not resolved in the window);
2. its first token (`clobTokenIds[0]`; the second token's book is the mirror image, so one is enough)
   has a valid book for at least 90% of the time from 16:00 to 24:00 UTC;
3. at least 50 trades are printed on that token between 16:00 and 24:00 UTC;
4. one tick for the whole period (from the listing; a change of tick excludes it).

Fewer than 10 markets: the study is still run and reported, with the count stated as too small for
intervals to mean much.

### 4.3 The adapter (capture to engine events)

- Events of the chosen token only: LEVEL from every applied level change (and from the differences
  between the engine's book and a new snapshot), TRADE from every trade, with the venue's side (a buyer is
  the aggressor on BID).
- **Time**: the venue's millisecond times, as nanoseconds from the episode's start. If a token's venue time
  goes back, the event gets the previous time (counted).
- **Trades before the book change** (the engine's rule T expects it; `docs/engine.md`): events of a token
  are grouped by venue time; within a group all TRADEs come before all LEVELs, each kind in the order
  received. Counted: groups in which a LEVEL of the traded price and side was received before the trade
  (the "other way round"), and trades whose group has no LEVEL of their price.
- **Sizes**: millionths of a share to lots of 0.01 share by rounding to the nearest lot (halves up); a
  positive size that rounds to 0 becomes 1 lot. Counted.
- **Gaps**: the strategy learns of a gap one feed latency after it begins (a timer), cancels its orders and
  sends nothing until the gap ends (plus one feed latency). Fills during a gap (from orders the cancel has
  not yet reached) count normally; their number is reported.

### 4.4 Episodes, time and price

- Episodes are the eight whole hours 16:00-17:00, ..., 23:00-24:00 UTC; 15:02-16:00 only builds the books.
  The engine gets the others' book at the episode's start as LEVEL events, then the events of the hour,
  then those of 10 more seconds (so that the last cancels and the unwinding meet the book of that time).
- Model time `t = (time - episode start) / 1 hour`, so `T` is the end of the hour. Each episode starts flat
  (`q = 0`, no cash) and is a separate run.
- `p` = the middle of the others' best bid and best ask in the strategy's view (after the feed latency),
  cut to `[1e-3, 1 - 1e-3]`. With one side empty, or a spread above 0.10, there is no `p`: the strategy
  cancels and waits.
- At `T` the strategy cancels both orders and, once they are gone, **unwinds** its inventory with one
  order that crosses the others' book as far as needed (a sell at the lowest tick or a buy at the highest:
  taker, fees paid). What the book cannot take is valued at the worst price (0 for a long, 1 for a short)
  and counted.
- Contracts do not settle in the window, so there is no settlement term; the paper's `q_T Y` is replaced by
  the unwinding (executable) and, for comparison, by `q_T` times the middle at `T` (marked; `E[Y | F_T] = p_T`
  in the model).

### 4.5 Engine settings

- Queue models: pessimistic, pro rata, optimistic (all three in the primary runs).
- Latency: feed, order and cancel 100 ms each in the primary runs (an assumption: not measured).
- Fees: the token's `feeSchedule.rate` if `feesEnabled`, else 0; maker rebate 0 and 0.25 (the venue's
  `rebateRate`, paid at once and in full in the engine: an upper bound) as the two bounds.
- Tick from the listing.

### 4.6 What is measured

Per episode and policy: PnL **executable** (after unwinding, fees and rebates included) and **marked** (at
the middle at `T`); number and volume of fills; mean `|q_T|`; the decomposition

    executable PnL = spread + inventory + rebates + unwinding,

with **spread** = `sum over fills of size x (middle - price)` for buys and `size x (price - middle)` for
sells (middle of the others' book at the venue when the fill happens), **inventory** = marked PnL minus
spread minus rebates (equal to `sum q d(middle)`), **unwinding** = executable minus marked (crossing cost
and taker fees; negative). **Markouts** of maker fills at 1, 10, 60 and 300 s: `sign x (middle(t + h) -
price)` per share (`sign` +1 for buys, -1 for sells), middle from the engine's book of the others at
`t + h` (fills whose horizon passes the episode's last event are left out and counted).

**Statistics.** The unit of independence is the market: episodes of one market share its news. Means are
over all market-episodes; 95% intervals by a bootstrap over markets (10,000 resamples, whole markets
drawn with all their episodes, percentile intervals, seed 20261218). Paired differences optimal minus
each other policy are computed per episode and bootstrapped the same way. Risk: std of episode PnL and
mean `|q_T|`, with the same bootstrap.

**Reading the advantage.** For each queue model and rebate bound, the paper's claim is called *kept* if
the interval of the mean executable PnL difference (optimal minus myopic, unbounded and bounded each)
contains 0 or lies above it, **and** the interval of the ratio of std of episode PnL (optimal over myopic)
lies below 1. It is called *lost* if the mean difference's interval lies below 0 or the std ratio's
interval lies above 1; otherwise *not decided*. With few markets most answers will be *not decided*;
that is reported as it is. If the median number of fills per episode of the optimal policy is below 2,
this is said first: the policy then hardly trades, and its "advantage" is mostly not trading.

### 4.7 Runs

- Primary: 4 policies x 3 queue models x 2 rebate bounds, latency 100 ms, episodes of one hour.
- Sensitivity, each at pro rata and rebate 0, counted as variants: latency 0 and 1 s; quotes rounded to
  the nearest tick instead of away from the middle; one episode of eight hours (16:00-24:00, `t` over the
  eight hours) instead of eight of one hour.

## 5. Variants counted

Part A: 7 configurations (A0, A0', A1 x 2 ticks, A2, A3 x 2 latencies, A4; A2 has three queue models, so
9 engine runs of 4 policies). Part B: 12 primary cells, 4 sensitivity runs of 4 policies. Any further run is
added here under "Changes" and counted.

## 6. Planted errors and tests

Before the replay numbers are reported, errors are planted in the new code (generator, adapter, policy
wrapper, harness, metrics) with `bench/mutations.py`, and the tests must notice each of them; the count is
reported with the ones that got through at first. Tests count what they reach (how many trades came the
other way round in a test stream, how many fills the bridge produced, how many gaps were crossed), so
that a test that reaches nothing fails.

## Changes

1. 2026-12-18, before any part B number (only the adapter's counts had been looked at). The venue
   resends whole books now and then while ours is known (1,283 times in the 13 chosen markets). The
   adapter stamped each with its receipt time, which is later than the venue time of the changes that
   follow, so 19,721 later facts had their time raised. A book that changes nothing in lots and closes no
   gap now leaves the clock alone; one that does change something is still applied at its receipt time,
   and is counted (`snapshots_that_changed_a_known_book`).
2. 2026-12-18, same moment. The last episode ends at 24:00 UTC, which is the cut: no fact after it may be
   read, so its 10 s tail (section 4.4) is impossible. The tail of each episode is `min(10 s, cut - end)`,
   so zero for the last one; markouts that would need facts past the last fact read are not computed and
   are counted.
3. 2026-12-18, after the primary run of part B. The primary run found a median of 0 fills per one-hour
   episode for every policy, so every verdict is "not decided" (section 4.6). To say why, one descriptive
   measure was added afterwards: once a second in the window, where the optimal policy's quotes at q = 0,
   rounded away from the middle, sit against the best prices of the others' book (`bench/replay_study.py
   describe`, `results/replay_describe.json`). It computes no PnL and changes no primary number; it is
   reported as found after the run.
4. 2026-12-18 (session 014), after a review of the paper. The descriptive measure of Changes 3 rebuilt
   the others' book without removing the opposite levels that a newer level crosses (the engine's rule L
   does remove them), so a crossed book could enter its medians. Fixed, and the measure run again; it
   now also reports how many crossed levels were removed and the model's spread after rounding to the
   tick (the first run reported it unrounded). Still descriptive, no PnL; no primary number changes.
5. 2026-12-18, wording only; no method, run or number changes. "Session NNN" in this file and in
   `docs/reproduction-rule.md` names a working session of this project; the commit history gives its date
   and time. "CLAUDE.md, open question to the owner" in section 0 refers to the author's private working
   notes: whether the developer terms of the other venue in the capture (Kalshi) allow this use is not
   settled, so its records are not read.
