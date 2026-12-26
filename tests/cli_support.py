# SPDX-License-Identifier: Apache-2.0

"""Run the native executable directly so tests observe its real exit status."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CLI = ROOT / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"


def invoke(*args):
    return subprocess.run(
        [CLI, *args], capture_output=True, encoding="utf8", timeout=15, check=False
    )


def invoke_polygraphy(*args, check=False):
    """Propagate the return value of the installed CLI, including failed comparisons."""
    entry = "from polygraphy.tools import main; raise SystemExit(main())"
    return subprocess.run(
        [sys.executable, "-c", entry, *args],
        capture_output=True,
        encoding="utf8",
        timeout=30,
        check=check,
    )
