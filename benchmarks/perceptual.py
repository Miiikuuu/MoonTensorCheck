# SPDX-License-Identifier: Apache-2.0
"""Time LPIPS with identical in-memory float32 inputs on one CPU thread."""

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from polygraphy.comparator import IterationResult
from polygraphy.logger import G_LOGGER

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "_build/native/release/build/benchmarks/benchmarks.exe"
sys.path.insert(0, str(ROOT / "tests/perceptual"))
from lpips_support import oracle  # noqa: E402


def image(n, factor):
    values = np.arange(n * n * 3) % 65521 * factor % 65521
    return IterationResult({"image": values.reshape(1, 3, n, n).astype(np.float32) / 65536.0})


def measure(model, compare, n, repeats):
    left, right = image(n, 1877), image(n, 887)
    args = [BENCH, str(n), str(repeats), "lpips", model]
    result = json.loads(subprocess.check_output(args, timeout=300))
    times = []
    for index in range(5 + repeats):
        start = time.perf_counter_ns()
        metric = compare(left, right)["image"]
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if index >= 5:
            times.append(elapsed)
    if not math.isclose(result["score"], metric.lpips, rel_tol=0, abs_tol=5e-7):
        raise ValueError((result["score"], metric.lpips))
    if result["passed"] != bool(metric):
        raise ValueError("verdict mismatch")
    return (
        statistics.median(result["samples_ms"]),
        statistics.median(times),
        result["score"],
        metric.lpips,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 224, 512])
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    if min(args.sizes) < 31 or max(args.sizes) > 4096 or min(args.repeats, args.trials) < 1:
        parser.error("use positive sample counts and sizes from 31 to 4096")
    torch.set_num_threads(1)
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        compare = oracle()
        print("trial,size,moontensorcheck_ms,polygraphy_ms,score,reference")
        for trial in range(1, args.trials + 1):
            for size in args.sizes:
                native, upstream, score, expected = measure(
                    args.model, compare, size, args.repeats
                )
                print(
                    f"{trial},{size},{native:.6f},{upstream:.6f},{score},{expected}", flush=True
                )


if __name__ == "__main__":
    main()
