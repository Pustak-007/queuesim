"""Throughput of the engines, with a correctness check on the same runs.

python bench/throughput.py results/throughput.json

1. The C++ venue on a long synthetic stream, without strategy (market data only) and with the C++
   quoting strategy of quote.hpp (one order a side at the touch, moved on every change): events per
   second, best of three runs, which must give the same hash of all messages.
2. The same strategy in Python (generate.QuoteAtTouch) on the C++ engine for the first million
   events: its messages must equal those of the C++ strategy, row for row.
3. The reference with the Python strategy on the first 5,000 events: equal to the C++ engine, byte for
   byte; and the C++ hash of the run without strategy equals the hash of the reference's messages.
"""

from __future__ import annotations

import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from queuesim.engine import Engine
from queuesim.generate import QuoteAtTouch, digest, market, run_reacting
from queuesim.reference import ReferenceEngine
from queuesim.spec import FILL, SETTLE, Config

TILE = 100_000  # events made by the generator; the long stream repeats them, shifted in time
LONG = 10_000_000
SHORT = 5_000
MIDDLE = 1_000_000


def stream(n: int) -> np.ndarray:
    base = np.asarray(market(random.Random(7), TILE, settle=False), dtype=np.int64)
    span = int(base[-1, 0]) + 1
    tiles = [base + np.array([k * span, 0, 0, 0, 0]) for k in range(-(-n // TILE))]
    out = np.concatenate(tiles)[:n]
    last = np.array([[out[-1, 0] + 1, SETTLE, 0, 0, 1]], dtype=np.int64)
    return np.ascontiguousarray(np.concatenate([out, last]))


def fnv(messages: list[tuple[int, ...]]) -> int:
    h = 1469598103934665603
    for m in messages:
        for v in m:
            u = v & (2**64 - 1)
            for i in range(8):
                h ^= (u >> (8 * i)) & 0xFF
                h = (h * 1099511628211) & (2**64 - 1)
    return h


def machine() -> dict:
    def sysctl(key: str) -> str:
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    return {
        "cpu": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2**30),
        "system": platform.platform(),
        "python": platform.python_version(),
        "note": "one core; other programs were running (the capture recorder among them)",
    }


def best_of_3(make, run) -> tuple[float, tuple]:
    results = []
    for _ in range(3):
        engine = make()
        start = time.perf_counter()
        found = run(engine)
        results.append((time.perf_counter() - start, found))
    if len({found for _, found in results}) != 1:
        raise SystemExit("the same run gave different messages")
    return min(s for s, _ in results), results[0][1]


def main(out: Path) -> None:
    config = Config(tick=10_000, feed_latency=3, order_latency=5, cancel_latency=2, fee_rate=10_000)
    events = stream(LONG)
    feed_seconds, (feed_count, _) = best_of_3(lambda: Engine(config, events), lambda e: e.run())
    quote_seconds, (quote_count, _, _) = best_of_3(
        lambda: Engine(config, events), lambda e: (*e.run_quoting(10)[:2], None)
    )

    # The same strategy in Python on the first million events must give the same messages.
    part = np.ascontiguousarray(np.concatenate([events[:MIDDLE], events[-1:]]))
    part[-1, 0] = part[-2, 0] + 1
    _, _, expected = Engine(config, part).run_quoting(10, collect=True)
    engine = Engine(config, part)
    start = time.perf_counter()
    driven = run_reacting(engine, QuoteAtTouch(10))
    driven_seconds = time.perf_counter() - start
    if not np.array_equal(np.asarray(driven, dtype=np.int64), expected):
        raise SystemExit("the C++ strategy and its Python twin differ")

    # The reference with the Python twin on the first part must agree with the C++ engine.
    short = np.ascontiguousarray(np.concatenate([events[:SHORT], events[-1:]]))
    short[-1, 0] = short[-2, 0] + 1
    reference = ReferenceEngine(config, short.tolist())
    start = time.perf_counter()
    slow = run_reacting(reference, QuoteAtTouch(10))
    slow_seconds = time.perf_counter() - start
    if digest(slow) != digest(run_reacting(Engine(config, short), QuoteAtTouch(10))):
        raise SystemExit("the engines differ on the short run")
    quiet = []
    reference = ReferenceEngine(config, short.tolist())
    while (m := reference.next()) is not None:
        quiet.append(m)
    if Engine(config, short).run() != (len(quiet), fnv(quiet)):
        raise SystemExit("the hash of the C++ run differs from the reference's messages")

    fills = int((expected[:, 1] == FILL).sum())
    result = {
        "machine": machine(),
        "stream": {
            "events": len(events),
            "tick": config.tick,
            "made_by": "generate.market, seed 7, 100,000 events repeated",
        },
        "cpp_market_data_only": {
            "messages": feed_count,
            "seconds_best_of_3": round(feed_seconds, 3),
            "events_per_second": round(len(events) / feed_seconds),
        },
        "cpp_with_cpp_quoting": {
            "messages": quote_count,
            "seconds_best_of_3": round(quote_seconds, 3),
            "events_per_second": round(len(events) / quote_seconds),
        },
        "cpp_with_python_quoting": {
            "events": len(part),
            "messages": len(driven),
            "fills": fills,
            "seconds": round(driven_seconds, 3),
            "events_per_second": round(len(part) / driven_seconds),
            "equal_to_cpp_quoting": True,
        },
        "reference_with_python_quoting": {
            "events": len(short),
            "messages": len(slow),
            "seconds": round(slow_seconds, 3),
            "events_per_second": round(len(short) / slow_seconds),
            "equal_to_cpp": True,
        },
    }
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
