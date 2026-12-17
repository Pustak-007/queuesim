"""Writes the numbers of README.md from results/*.json (no number in the README is typed by hand).

python bench/report.py     rewrites the part of README.md between the two "results" markers
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
START, END = "<!-- results: written by bench/report.py -->", "<!-- end of results -->"


def millions(x: float) -> str:
    return f"{x / 1e6:.1f} million"


def block() -> str:
    speed = json.loads((ROOT / "results" / "throughput.json").read_text())
    planted = json.loads((ROOT / "results" / "mutations.json").read_text())
    tests = json.loads((ROOT / "results" / "tests.json").read_text())["tests"]
    machine = speed["machine"]
    noticed = sum(r["noticed"] for r in planted)
    golden = sum(r["only_by_golden"] for r in planted)
    missed = [r for r in planted if not r["noticed"] and not r["only_by_golden"]]
    by_golden = [r for r in planted if r["only_by_golden"]]
    lines = [
        START,
        f"Measured on an {machine['cpu']} with {machine['memory_gb']} GB, one core, other programs running"
        f" ({speed['stream']['events']:,} synthetic events, tick {speed['stream']['tick'] / 1e6:g}):",
        "",
        "| run | events per second |",
        "|---|---|",
        f"| C++ venue, market data only | {millions(speed['cpp_market_data_only']['events_per_second'])} |",
        f"| C++ venue with the C++ quoting strategy | {millions(speed['cpp_with_cpp_quoting']['events_per_second'])} |",
        f"| C++ venue with the same strategy in Python | {speed['cpp_with_python_quoting']['events_per_second']:,} |",
        f"| Python reference with the Python strategy | {speed['reference_with_python_quoting']['events_per_second']:,} |",
        "",
        f"The Python strategy gives the same {speed['cpp_with_python_quoting']['messages']:,} messages as the C++"
        f" one on the first {speed['cpp_with_python_quoting']['events']:,} events, and the reference the same"
        f" bytes as the C++ engine on the first {speed['reference_with_python_quoting']['events']:,}.",
        "",
        f"{tests} tests. Of {len(planted)} errors planted one at a time in the C++ engine, the reference, the"
        f" shared rules, the data cut, the random generators and the benchmark strategy, {noticed} make the tests fail;"
        f" {golden} more are caught only by the stored hashes of the golden replays"
        + (f" ({', '.join(r['error'] for r in by_golden)})" if by_golden else "")
        + f"; {len(missed)} get through"
        + (f": {'; '.join(r['file'] + ', ' + r['error'] for r in missed)}." if missed else "."),
        END,
    ]
    return "\n".join(lines)


def main() -> None:
    text = README.read_text()
    before, rest = text.split(START)
    _, after = rest.split(END)
    README.write_text(before + block() + after)


if __name__ == "__main__":
    main()
