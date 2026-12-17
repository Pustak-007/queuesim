"""Runs the tests against a copy of the package: python bench/tests_from.py COPY [pytest arguments].

The editable install puts an import hook in front of sys.path, so PYTHONPATH alone would test the
installed code instead of the copy and every planted error would look missed (or, worse, a control
run would test the wrong thing). This removes the hook and refuses to run unless queuesim and its
C++ module are imported from the copy.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    copy = Path(sys.argv[1]).resolve()
    sys.meta_path[:] = [f for f in sys.meta_path if "ScikitBuild" not in type(f).__name__]
    sys.path.insert(0, str(copy))
    import queuesim._core

    import queuesim

    for module in (queuesim, queuesim._core):
        if not Path(module.__file__ or "").resolve().is_relative_to(copy):
            raise SystemExit(f"{module.__name__} came from {module.__file__}, not from {copy}")
    import pytest

    return int(pytest.main(sys.argv[2:]))


if __name__ == "__main__":
    sys.exit(main())
