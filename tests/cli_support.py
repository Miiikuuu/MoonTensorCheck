# SPDX-License-Identifier: Apache-2.0

"""Run the native executable directly so tests observe its real exit status."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CLI = ROOT / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"


def invoke(*args):
    return subprocess.run(
        [CLI, *args], capture_output=True, encoding="utf8", timeout=15, check=False
    )
