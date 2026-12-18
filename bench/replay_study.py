"""Part B of docs/replay-rule.md: the four policies on the development capture.

python bench/replay_study.py survey   # choice of markets (section 4.2) -> results/replay_markets.json
python bench/replay_study.py extract  # engine events of the chosen tokens -> data/derived/queuesim/
python bench/replay_study.py run      # the runs of section 4.7 -> results/replay_study.json

Reads only sealed segments of the development period (2026-12-17 15:02 to 24:00 UTC) through
`queuesim.capture`, which refuses anything after the cut. The extracted events stay outside the
repository (venue data).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT = ROOT.parent.parent
RAW = PROJECT / "data" / "raw"
DERIVED = PROJECT / "data" / "derived" / "queuesim"
MARKETS = ROOT / "results" / "replay_markets.json"

PERIOD_START = datetime(2026, 12, 17, 15, 2, tzinfo=UTC)
WINDOW_START = datetime(2026, 12, 17, 16, 0, tzinfo=UTC)
WINDOW_END = datetime(2026, 12, 18, 0, 0, tzinfo=UTC)
NOT_RESOLVED_BEFORE = "2026-12-18T00:00:00Z"
MIN_TRUSTED = 0.90
MIN_TRADES = 50


def survey() -> None:
    from queuesim.capture import Survey, run

    began = time.monotonic()
    s = Survey(WINDOW_START, WINDOW_END)
    run(s, RAW, WINDOW_END)
    s.close()
    window_ns = (WINDOW_END - WINDOW_START).total_seconds() * 1e9
    chosen, failed = [], {}
    reasons = ("listing", "end date", "trusted time", "trades", "tick")
    for market, entry in sorted(s.listed.items()):
        token = entry.tokens[0]
        why = None
        if not entry.accepting_and_open:
            why = "listing"
        elif min(entry.end_dates) < NOT_RESOLVED_BEFORE:
            why = "end date"
        elif s.trusted_ns.get(token, 0) < MIN_TRUSTED * window_ns:
            why = "trusted time"
        elif s.trades_in_window.get(token, 0) < MIN_TRADES:
            why = "trades"
        elif len(entry.ticks) != 1:
            why = "tick"
        if why is None:
            chosen.append(
                {
                    "market": market,
                    "token": token,
                    "question": entry.question,
                    "tick": next(iter(entry.ticks)),
                    "fee_rates": sorted(entry.fee_rates),
                    "end_dates": sorted(entry.end_dates),
                    "trades": s.trades_in_window.get(token, 0),
                    "trusted": s.trusted_ns.get(token, 0) / window_ns,
                }
            )
        else:
            failed[why] = failed.get(why, 0) + 1
    record = {
        "rule": "docs/replay-rule.md, section 4.2",
        "window": [WINDOW_START.isoformat(), WINDOW_END.isoformat()],
        "markets_listed": len(s.listed),
        "chosen": chosen,
        "failed_first_at": {r: failed.get(r, 0) for r in reasons},
        "checker": {k: v for k, v in sorted(s.counts.items()) if not k.startswith("changes_skipped")},
        "seconds": time.monotonic() - began,
    }
    MARKETS.write_text(json.dumps(record, indent=1) + "\n")
    print(f"{len(chosen)} markets chosen of {len(s.listed)}; failed first at {record['failed_first_at']}")


if __name__ == "__main__":
    {"survey": survey}[sys.argv[1]]()
