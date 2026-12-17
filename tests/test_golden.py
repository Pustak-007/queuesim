"""Golden replays (bench/golden.py): the stored hashes of fixed runs, on both engines."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import golden  # noqa: E402


def test_golden_replays_are_unchanged() -> None:
    stored = json.loads(golden.FILE.read_text())
    assert golden.compute() == stored
    assert len(stored) == len(golden.CASES)
    assert all(case["messages"] > 2_000 for case in stored.values())
