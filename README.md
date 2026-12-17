# queuesim

**Question.** Does the optimal quoting policy of Feil and Nendel, *Optimal market making in prediction
markets* (arXiv:2607.17991, 2026), keep its advantage over a myopic quoter when its fills come from an
order book with queues, latency and fees, instead of from the Poisson intensities of the paper?

**Answer.** Not yet known. This repository is being built in steps; so far it holds the engine and its
checks. The reproduction of the paper's HJB solution and the replay study come next, each with its
evaluation rule committed before it is run.

## What is here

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
- A C++ fuzz test under the undefined-behaviour sanitizer (and the address sanitizer on Linux), without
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

200 tests. Of 71 errors planted one at a time in the C++ engine, the reference, the shared rules, the data cut, the random generators and the benchmark strategy, 71 make the tests fail; 0 more are caught only by the stored hashes of the golden replays; 0 get through.
<!-- end of results -->

## Data

Captured venue data are not part of this repository. Any loader of captured data must call
`queuesim.period.check_period` first: captured prices from 2026-12-18 00:00 UTC on are closed to this
project until the test of a sister project on those days has been run.

## Reproduce

    pip install ".[dev]"                     # builds the C++ module
    pytest -q
    python bench/golden.py                   # golden replays
    python bench/throughput.py results/throughput.json
    python bench/mutations.py results/mutations.json
    python bench/report.py                   # numbers of this README
    cmake -S . -B build/fuzz && cmake --build build/fuzz && ctest --test-dir build/fuzz

## Licence

MIT. Author: Pustak Poudel.
