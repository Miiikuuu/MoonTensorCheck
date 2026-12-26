# SPDX-License-Identifier: Apache-2.0
"""Time short CLI commands while keeping a timeout and visible failure diagnostics."""

import os
import statistics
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


def time_exports(work, flags, repeats, check):
    """Warm both CLIs, rotate launch order and validate every export outside timing."""
    timings = {name: [] for name in PROGRAMS}
    # Collect temporary inference artifacts with the other trial files.
    env = {**os.environ, "TMPDIR": str(work)}
    for i in range(repeats + 1):
        for name in reversed(PROGRAMS) if i % 2 else PROGRAMS:
            out = work / f"{name}.onnx"
            out.unlink(missing_ok=True)
            elapsed = time_cli(name, *flags, "-o", out, env=env)
            check(out)
            if i:
                timings[name].append(elapsed)
    return statistics.median(timings["mtc"]), statistics.median(timings["polygraphy"])
