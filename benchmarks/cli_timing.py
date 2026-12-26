# SPDX-License-Identifier: Apache-2.0
"""Time short CLI commands while keeping a timeout and visible failure diagnostics."""

import subprocess
import sys
from time import perf_counter_ns

from streaming import CLI

PROGRAMS = {
    "mtc": [CLI],
    "polygraphy": [
        sys.executable,
        "-c",
        "from polygraphy.tools import main; raise SystemExit(main())",
    ],
}


def time_cli(name, *args, env=None):
    command = [*PROGRAMS[name], *args]
    # On POSIX, wait(timeout) polls with increasing sleep intervals. Read
    # the pipes to EOF to avoid charging the polling interval to short runs.
    start = perf_counter_ns()
    result = subprocess.run(command, env=env, capture_output=True, timeout=120)
    elapsed = (perf_counter_ns() - start) / 1e6
    if result.returncode:
        sys.stderr.buffer.write(result.stdout)
        sys.stderr.buffer.write(result.stderr)
        result.check_returncode()
    return elapsed
