"""Golden replays: fixed streams and strategies whose messages are stored as a hash.

python bench/golden.py            checks tests/golden/golden.json
python bench/golden.py --write    writes it (only after a change to the rules, said in the commit)

The cases run on both engines; a change of any message, in either, changes a hash.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from queuesim.engine import Engine
from queuesim.generate import Reacting, digest, market, run_reacting, run_schedule, schedule
from queuesim.reference import ReferenceEngine
from queuesim.spec import Config

FILE = Path(__file__).resolve().parent.parent / "tests" / "golden" / "golden.json"

CASES = [
    # (name, seed, config, reacting strategy?)
    ("pessimistic, fixed orders", 1, Config(tick=10_000, queue_model=0), False),
    ("pro rata, fixed orders, latencies", 2, Config(tick=10_000, feed_latency=3, order_latency=5, cancel_latency=1, queue_model=1), False),
    ("optimistic, fixed orders, fees", 3, Config(tick=10_000, queue_model=2, fee_rate=10_000, rebate_rate=250_000), False),
    ("pessimistic, reacting, fees and latencies", 4, Config(tick=10_000, feed_latency=2, order_latency=2, queue_model=0, fee_rate=50_000), True),
    ("pro rata, reacting, tick 0.001", 5, Config(tick=1_000, feed_latency=1, queue_model=1, fee_rate=30_000), True),
    ("optimistic, reacting, calm stream", 6, Config(tick=10_000, order_latency=4, queue_model=2, rebate_rate=1_000_000, fee_rate=10_000), True),
]  # fmt: skip


def replay(engine_class, seed: int, config: Config, reacting: bool) -> dict:
    rng = random.Random(seed)
    events = market(rng, 2_000, tick=config.tick, calm=seed == 6)
    engine = engine_class(config, events)
    if reacting:
        messages = run_reacting(engine, Reacting(seed, config.tick))
    else:
        messages = run_schedule(engine, schedule(rng, events, 300, config.tick))
    return {"messages": len(messages), "sha256": digest(messages), "account": list(engine.account())}


def compute() -> dict:
    out = {}
    for name, seed, config, reacting in CASES:
        fast, slow = (replay(e, seed, config, reacting) for e in (Engine, ReferenceEngine))
        if fast != slow:
            raise SystemExit(f"{name}: the engines differ")
        out[name] = fast
    return out


if __name__ == "__main__":
    found = compute()
    if sys.argv[1:] == ["--write"]:
        FILE.write_text(json.dumps(found, indent=1) + "\n")
    elif json.loads(FILE.read_text()) != found:
        raise SystemExit("golden replays changed")
    print(json.dumps(found, indent=1))
