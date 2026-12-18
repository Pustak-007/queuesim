# queuesim

**Question.** Does the optimal quoting policy of Feil and Nendel, *Optimal market making in prediction
markets* (arXiv:2607.17991, 2026), keep its advantage over a myopic quoter when its fills come from an
order book with queues, latency and fees, instead of from the Poisson intensities of the paper?

**Answer so far.** In the paper's own model, yes: solved again from the equations, its optimal policy
has the paper's numbers within the Monte Carlo error in the primary run (less closely with exact maximisers;
ours lie slightly above the paper's), and keeps nearly the mean profit of the myopic quoter with a much narrower
spread of outcomes. The paper's baseline numbers, however, are only matched if the baseline is
withdrawn at the inventory bound, which its footnote 4 says was not done. On the engine, with the paper's
order flow (which carries no information) arriving at a book with queues, ticks and latency, all policies earn
less, and the optimal one keeps its much smaller spread of outcomes. On one evening of captured order books the question cannot
be answered: quoted as the paper's parameters say, the policies sit several ticks behind the best prices and
hardly trade (the optimal and the myopic quoter end most episodes with the same PnL), so no verdict is reached
(a small sample, reported as found).

![PnL and final inventory of the three policies](results/figures/fig5_densities.png)

## What is here

- `paper/queuesim.pdf`: the paper (11 pages). Every number in it is written by `paper/make.py` from
  `results/*.json` into `paper/results.tex`; `paper/build.sh` rebuilds it.
- `docs/model.md`: the paper's model, control problem, numerical scheme and parameters, what can be
  reproduced (Table 2 is the only table of numbers) and what the paper leaves open.
- `docs/engine.md`: the rules of the engine. One binary contract; the other traders' level-2 book from
  data or a generator; own orders with their place in the queue under three assumptions about
  cancellations (pessimistic, pro rata, optimistic); latencies for market data, orders and cancels;
  the venue's taker fee `r p (1 - p)` rounded per fill and an optional maker rebate; settlement at 0 or 1.
  Integers only (nanoseconds, millionths of a dollar, lots of 0.01 share).
- `cpp/include/queuesim/engine.hpp`: the engine in C++20, no exceptions, with Python bindings.
- `src/queuesim/reference.py`: the same rules written as plainly and slowly as possible. Every test
  that runs random streams runs both engines side by side and demands equal messages, queue positions
  and accounts after every message.

## The paper in its own model

`docs/reproduction-rule.md` fixed, before any number existed, how grids are chosen, which checks must
pass, the Monte Carlo conventions, and what counts as reproduced; its "Changes" section lists what was
changed afterwards and why. `src/queuesim/model.py` holds the model of section 4.1 and the maximisers
of Proposition 3.2 (roots of a cubic); `src/queuesim/hjb.py` the scheme of section 4.2 and a second,
independent solver in the log-odds; `src/queuesim/paper_mc.py` the Monte Carlo of section 4.4 with the
optimal, the myopic and an Avellaneda-Stoikov quoter (Avellaneda and Stoikov 2008, with the size-Delta
spread term of Gueant, Lehalle and Fernandez-Tapia 2013, on the price's own variance and the paper's
k(t)). Checks: curvature condition of Assumption 3.1 on Table 1, maximisers against brute force,
Prop. 3.2 (iv), mirror symmetry, the frozen-price limit against an ODE solver with order one, the
spread-income limit against an independent simulation, the second route, and the solver's value
against the simulated objective.

<!-- reproduction: written by bench/report.py -->
Grid chosen by the rule's convergence study, never by the paper's numbers: 2000 time steps, 800 price intervals, quote grid 100,000. The paper's fixed-point iteration diverges at 125 and 250 time steps (no contraction); no pair of finer levels met the value tolerance 0.001 (last gap 0.0022, quotes 4e-05), so the finest level is used and that gap is the error estimate. Measured orders: 1.00 in the time step, 2.00 in the price step (value at t = 0, p = 1/2, q = 0). The second route (log-odds grid, policy iteration, exact maximisers) differs by 2e-06 in that value and 9e-06 in the quotes. Figure 4 needs 4000 time steps: at 2000 the iteration diverges for gamma_T = 2e-3. One solve of Table 1 takes 26 s.

Table 2, 10,000 paths, seed 20261218; ours with its standard error; 'yes' if within 2 sqrt(2) standard errors of the paper (both are 10,000-path estimates):

| policy | mean PnL | std PnL | mean abs q_T | VaR 5% | ES 5% |
|---|---|---|---|---|---|
| baseline, paper | 12.47 | 28.11 | 49.37 | 32.41 | 40.50 |
| baseline, ours | 12.72 (0.36) yes | 35.71 (0.28) no | 58.19 (0.44) no | 45.54 (0.86) no | 63.18 (1.02) no |
| optimal, paper | 12.39 | 10.34 | 15.23 | 4.20 | 9.68 |
| optimal, ours | 12.45 (0.11) yes | 10.56 (0.08) yes | 15.46 (0.13) yes | 4.69 (0.21) yes | 10.11 (0.34) yes |
| baseline withdrawn at the bound, ours (post hoc) | 12.54 (0.28) yes | 28.15 (0.16) yes | 49.08 (0.30) yes | 33.35 (0.50) yes | 41.49 (0.47) yes |
| Avellaneda-Stoikov, ours | 12.75 (0.21) | 21.29 (0.16) | 35.60 (0.26) | 21.66 (0.45) | 31.76 (0.59) |

Primary run: 6 of 10 numbers reproduced. The optimal row matches, though all five of ours lie above the paper's and only 3 of five pass the stricter test (the paper's number inside our 95% interval); with exact maximisers instead of the quote grid 3 of five match, with half the time step 5 of five. The baseline row matches only in its mean. Read as footnote 4 says (myopic quotes, no inventory bound), 2,665 of 10,000 baseline paths pass the bound, not 'very rarely'; with the quotes withdrawn at the bound (a variant added after seeing the primary run, and counted) all five baseline numbers match. Optimal minus baseline on the same paths: mean -0.27 (95% interval -0.99 to 0.46), std -25.1 (-25.7 to -24.6). Table 2 was run 4 ways (primary; exact maximisers; half time step; bounded baseline).

The solver's value at t = 0, p = 1/2, q = 0 is 12.268; the simulated objective of the optimal policy is 12.188 (0.052), of the baseline 11.07, of Avellaneda-Stoikov 11.94.

Figures: 11 of 15 statements of the rule hold. Fail: F1d (spreads inside the paper's axis [0.0400, 0.0575]: lowest 0.0392); F2c (curves meet near the boundaries (range at p = 0.02, 0.98 below a tenth of that at 1/2): 0.24 of it); F3b (abs skew within the colour scale 0.03: largest 0.045); F4a (Fig. 4 monotone, zero at q = 0, within 0.05: largest 0.090).
<!-- end of reproduction -->

## The paper's flow on the engine (synthetic books)

`docs/replay-rule.md` fixed the policies, the conversion of quotes into orders, the setups, the bridge
test and the statistics before any number of this or the next section existed; its "Changes" lists what
was changed afterwards. `src/queuesim/synthetic.py` turns the paper's intensities into aggressive orders
with limit prices (an order with limit at or beyond a quote fills it, so a resting quote is reached at the
paper's rate), `src/queuesim/quoting.py` turns quotes into orders, `src/queuesim/lockstep.py` runs many
paths on the engine side by side.

<!-- synthetic: written by bench/report.py -->
4,000 paths of the paper's model (Table 1, prices as in the Monte Carlo above), seed 20261218; 29 minutes on four cores. Bridge (engine with zero latency, optimistic queue, tick 0.000001, no fees, against the Monte Carlo on the same paths): 20 of 20 checks within 3 standard errors (largest 1.3 SE: std_pnl, myopic_unbounded).

Mean PnL with its standard error, std of PnL in brackets, mean fills per path of the optimal policy:

| setup | fills | optimal | myopic | myopic, bounded | Avellaneda-Stoikov | optimal minus myopic, mean (95%) |
|---|---|---|---|---|---|---|
| A0 bridge | 52.9 | 12.58 (0.16) [10.4] | 13.48 (0.56) [35.6] | 13.06 (0.44) [27.9] | 12.96 (0.34) [21.3] | -0.91 (-1.84 to 0.03) |
| A0' Delta orders | 52.9 | 12.58 (0.16) [10.4] | 13.48 (0.56) [35.6] | 13.06 (0.44) [27.9] | 12.95 (0.34) [21.3] | -0.90 (-1.83 to 0.03) |
| A1 tick 0.001 | 51.8 | 12.56 (0.16) [10.4] | 13.39 (0.56) [35.4] | 13.03 (0.44) [27.9] | 12.87 (0.34) [21.2] | -0.84 (-1.76 to 0.09) |
| A1 tick 0.01 | 43.0 | 12.33 (0.17) [10.9] | 13.03 (0.51) [32.3] | 12.72 (0.43) [27.0] | 12.69 (0.32) [20.4] | -0.70 (-1.51 to 0.10) |
| A2 pessimistic | 31.9 | 8.81 (0.16) [10.2] | 9.35 (0.42) [26.9] | 9.22 (0.39) [24.5] | 8.93 (0.29) [18.6] | -0.54 (-1.17 to 0.09) |
| A2 pro rata | 32.2 | 8.89 (0.16) [10.2] | 9.46 (0.43) [26.9] | 9.32 (0.39) [24.5] | 9.01 (0.29) [18.6] | -0.57 (-1.20 to 0.06) |
| A2 optimistic | 32.1 | 8.89 (0.16) [10.2] | 9.46 (0.43) [26.9] | 9.32 (0.39) [24.5] | 9.01 (0.29) [18.6] | -0.57 (-1.20 to 0.06) |
| A3 latency 100 ms | 31.2 | 8.58 (0.16) [10.2] | 9.10 (0.41) [26.1] | 8.96 (0.38) [24.0] | 8.55 (0.29) [18.3] | -0.52 (-1.13 to 0.09) |
| A3 latency 1 s | 24.5 | 6.41 (0.15) [9.2] | 6.65 (0.36) [23.0] | 6.60 (0.35) [22.0] | 6.53 (0.27) [17.0] | -0.24 (-0.81 to 0.33) |
| A4 fee 0.01 rebate 0.25 | 32.2 | 9.08 (0.16) [10.2] | 9.65 (0.43) [26.9] | 9.50 (0.39) [24.5] | 9.19 (0.29) [18.6] | -0.57 (-1.20 to 0.06) |

A0' re-quotes after each fill instead of waiting for the next step; A1 rounds quotes away from the middle to the tick; A2 puts the others' 100 shares on each of ten levels per side, from one tick around p outwards, so that a quote waits behind the others at its price and is reached only by orders that sweep whole levels; A3 adds feed, order and cancel latency to A2 pro rata; A4 adds the taker fee 0.01 and a maker rebate of a quarter of it (no fee is ever paid: the quotes are post-only and part A does not unwind, so A4 measures the rebate). The paper's flow carries no information, so the book can only take fills away; adverse selection is not tested here. Behind the book the optimal policy earns 8.89 instead of 12.58, the myopic one 9.46 instead of 13.48; the std of the optimal policy's PnL is 0.29 to 0.40 of the myopic one's across the setups.
<!-- end of synthetic -->

## Captured books (one evening of development data)

`src/queuesim/capture.py` reads the recorder's sealed segments through eventbook's checked books (closed
from 2026-12-18 00:00 UTC on), `src/queuesim/adapter.py` turns each token's book into engine events
(trades before the book change they explain, sizes to lots, gaps after lost connections), and
`src/queuesim/replay.py` runs one policy on one hour: the model's time [0, 1] is the hour, p is the middle
of the others' book, quotes are renewed every second and on every change of middle or inventory, and at
the end the policy cancels and crosses the spread with what it holds. PnL is executable: after crossing,
taker fees and rebates.

<!-- replay: written by bench/report.py -->
**First: the policies hardly trade.** The optimal policy's median number of fills per one-hour episode is 0 in every primary cell (mean 0.34 to 0.35); the other policies trade as little. What follows is therefore mostly the PnL of not trading, and the queue model and the rebate hardly matter.

Development capture of one evening, 16:00 to 24:00 UTC on 17 December 2026 (warm-up from 15:02). Of 1,897 listed markets, 13 meet the rule's conditions (open, ending after the evening, book trusted for 90% of the window, at least 50 trades, one tick); the others failed first at: listing 338, end date 498, trusted time 679, trades 369. Ticks: 6 at 0.01, 7 at 0.001; 3 of the 13 charge a taker fee. **13 markets, 8 one-hour episodes each, on one evening: a small sample**, and the intervals below (bootstrap over markets) are wide for that reason.

Adapter: 945,514 events, 1,567 trades; 0 trades arrived after a book change of the same venue millisecond and were put first; 2 arrived after the facts of their millisecond had gone out (sent at once, counted); 193 facts had their time raised to keep the clock monotone; 49 gaps (lost connection until the next book); 9,653 level sizes and 263 trade sizes rounded to the engine's lot of 0.01 share.

Mean executable PnL per one-hour episode in dollars, 95% interval in brackets; std of episode PnL; verdict on the paper's claim against the myopic quoter (unbounded / bounded):

| cell | optimal | myopic | myopic, bounded | Avellaneda-Stoikov | std optimal / myopic | verdict | median fills (optimal) |
|---|---|---|---|---|---|---|---|
| optimistic/rebate_0 | 0.00 (-0.04 to 0.03) [0.17] | -0.01 (-0.04 to 0.03) [0.18] | -0.01 (-0.04 to 0.03) [0.18] | 0.00 (-0.04 to 0.02) [0.18] | 0.95 (0.94 to 1.00) | not decided / not decided | 0 |
| optimistic/rebate_0.25 | 0.00 (-0.04 to 0.03) [0.17] | -0.01 (-0.04 to 0.03) [0.18] | -0.01 (-0.04 to 0.03) [0.18] | 0.00 (-0.04 to 0.02) [0.18] | 0.95 (0.94 to 1.00) | not decided / not decided | 0 |
| pessimistic/rebate_0 | 0.00 (-0.04 to 0.03) [0.17] | -0.01 (-0.04 to 0.03) [0.18] | -0.01 (-0.04 to 0.03) [0.18] | 0.00 (-0.04 to 0.02) [0.18] | 0.95 (0.94 to 1.00) | not decided / not decided | 0 |
| pessimistic/rebate_0.25 | 0.00 (-0.04 to 0.03) [0.17] | -0.01 (-0.04 to 0.03) [0.18] | -0.01 (-0.04 to 0.03) [0.18] | 0.00 (-0.04 to 0.02) [0.18] | 0.95 (0.94 to 1.00) | not decided / not decided | 0 |
| pro_rata/rebate_0 | 0.00 (-0.04 to 0.03) [0.17] | -0.01 (-0.04 to 0.03) [0.18] | -0.01 (-0.04 to 0.03) [0.18] | 0.00 (-0.04 to 0.02) [0.18] | 0.95 (0.94 to 1.00) | not decided / not decided | 0 |
| pro_rata/rebate_0.25 | 0.00 (-0.04 to 0.03) [0.17] | -0.01 (-0.04 to 0.03) [0.18] | -0.01 (-0.04 to 0.03) [0.18] | 0.00 (-0.04 to 0.02) [0.18] | 0.95 (0.94 to 1.00) | not decided / not decided | 0 |
| eight_hours | -0.18 (-0.43 to 0.00) [0.42] | -0.30 (-0.79 to -0.01) [0.83] | -0.30 (-0.79 to -0.01) [0.83] | -0.22 (-0.58 to 0.05) [0.61] | 0.50 (0.46 to 1.16) | not decided / not decided | 1 |
| latency_0 | -0.01 (-0.06 to 0.03) [0.23] | -0.03 (-0.11 to 0.03) [0.36] | -0.03 (-0.11 to 0.03) [0.36] | -0.02 (-0.08 to 0.02) [0.29] | 0.63 (0.58 to 1.14) | not decided / not decided | 0 |
| latency_1s | 0.00 (-0.04 to 0.04) [0.18] | -0.01 (-0.05 to 0.04) [0.19] | -0.01 (-0.05 to 0.04) [0.19] | -0.01 (-0.04 to 0.03) [0.18] | 0.96 (0.94 to 1.26) | not decided / not decided | 0 |
| nearest_tick | -0.01 (-0.06 to 0.03) [0.23] | -0.02 (-0.07 to 0.03) [0.26] | -0.02 (-0.07 to 0.03) [0.26] | -0.03 (-0.09 to 0.02) [0.33] | 0.89 (0.49 to 1.01) | not decided / not decided | 0 |

Primary cells (queue model / maker rebate): 0 of 12 verdicts 'kept', 0 'lost', 12 'not decided'. Latency 100 ms each way in the primary cells; the last four rows are the rule's sensitivity runs at pro rata, no rebate (latency 0 and 1 s, quotes rounded to the nearest tick, one eight-hour episode per market).

The comparison is nearly empty: in the cell optimistic/rebate_0 the optimal and the unbounded myopic quoter end 102 of 104 episodes with exactly the same PnL, so the ratio of standard deviations rests on the remaining few, and the upper end of its interval (1.00) comes from resamples that contain only markets where the two coincide. With 13 markets the percentile bootstrap over markets is likely to give intervals that are too narrow.

Why, measured after the primary run (rule, Changes 3 and 4; no PnL): once a second, the optimal quotes at zero inventory against the best prices of the others. Before rounding, the model quotes a median spread of 0.047 (median over markets; 0.049 after rounding away from the middle), the captured books 0.010 (per market 0.001 to 0.020); the rounded bid sits a median of 2 to 23 ticks behind the best bid, and at least one quote is at or inside the best prices 2.0% of the time (in 3 of the 13 markets at all). From counts already reported: the 13 markets print 1,363 trades in 104 market-hours, about 13 an hour of any size at any price, while in the paper's model the optimal policy alone is filled 52.9 times an hour. Table 1 of the paper describes a market with a wider optimal spread and more activity than these books show.
<!-- end of replay -->

## Checks

- Differential tests on random streams with random fixed schedules and a strategy that reacts to its
  messages; the tests count what the runs reached (every kind of refusal, cancel and fill), so that a
  generator that stops reaching the rules fails them.
- Invariants after every message: cash and shares conserved over us, the other traders and the venue;
  others' book never crossed; no own order crossing it; queue positions never grow.
- Strict clock: a strategy hears of an event one feed latency after it, and a test in which seeing the
  future would pay fails if that is broken.
- Fill ordering across queue models, stated with its exceptions in `docs/engine.md` and tested on both
  sides (it holds for fixed schedules without self-cross refusals; a built case shows it failing after one).
- A C++ fuzz test under the undefined-behaviour sanitizer (the address sanitizer is set up for Linux in CI, which has not run yet), without
  exceptions, with sizes up to 10 million shares to reach the 128-bit fee arithmetic.
- Golden replays: stored hashes of the messages of fixed runs (`tests/golden/golden.json`).
- Planted errors (`bench/mutations.py`), each in a fresh copy, with a guard against testing the
  installed code by mistake.

<!-- results: written by bench/report.py -->
Measured on an Apple M3 with 8 GB, one core, other programs running (10,000,001 synthetic events, tick 0.01):

| run | events per second |
|---|---|
| C++ venue, market data only | 16.3 million |
| C++ venue with the C++ quoting strategy | 9.3 million |
| C++ venue with the same strategy in Python | 115,435 |
| Python reference with the Python strategy | 11,057 |

The Python strategy gives the same 1,435,108 messages as the C++ one on the first 1,000,001 events, and the reference the same bytes as the C++ engine on the first 5,001.

292 tests. Of 159 errors planted one at a time in the C++ engine, the reference, the shared rules, the data cut, the random generators, the benchmark strategy, the HJB model and solver, the Monte Carlo of the paper, the synthetic books, the quoting wrapper, the lockstep and replay harnesses and the capture adapter, 159 make the tests fail; 0 more are caught only by the stored hashes of the golden replays; 0 get through. On their first runs 20 of them got through and were closed by new tests (`results/planted_first_runs.json`).
<!-- end of results -->

## Data

Captured venue data are not part of this repository. Any loader of captured data must call
`queuesim.period.check_period` first: captured prices from 2026-12-18 00:00 UTC on are closed to this
project until the test of a sister project on those days has been run.

## Reproduce

    uv venv -p 3.12 && source .venv/bin/activate   # Python 3.12, uv: https://docs.astral.sh/uv/
    uv pip install ".[dev,figures]"          # builds the C++ module
    pytest -q                                # tests of the capture reader are skipped without eventbook
    python bench/golden.py                   # golden replays
    python bench/throughput.py results/throughput.json
    python bench/mutations.py results/mutations.json
    python bench/hjb_study.py results/hjb_study.json                  # grid choice, about 8 minutes
    python bench/reproduce_paper.py results/hjb_study.json results/paper_reproduction.json results/figures
    python bench/synthetic_study.py results/synthetic_study.json      # part A, about 30 minutes on 4 cores
    python bench/replay_study.py survey      # part B: needs the captured data (not included) and pip install ".[capture]"
    python bench/replay_study.py extract
    python bench/replay_study.py run         # about 20 minutes on 4 cores
    python bench/replay_study.py describe
    python bench/report.py                   # numbers of this README
    sh paper/build.sh                        # numbers, tables and figures of the paper, then pdflatex + bibtex
    cmake -S . -B build/fuzz && cmake --build build/fuzz && ctest --test-dir build/fuzz
    # on macOS add -DADDRESS_SANITIZER=OFF to the first cmake: the address sanitizer of Apple clang aborts at start-up

## Licence

MIT. Author: Pustak Poudel.
