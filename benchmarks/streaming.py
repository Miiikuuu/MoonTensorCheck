# SPDX-License-Identifier: Apache-2.0

"""Measure peak RSS for one saved run and a directory with the same samples."""

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from polygraphy.comparator import Comparator, L2CompareFunc, RunResults
from polygraphy.json.serde import IterationWriter
from polygraphy.logger import G_LOGGER

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"


def save(directory, size, count):
    a = np.arange(size, dtype="float64")
    b = a.copy()
    b[0] += 2**-18
    runs = RunResults()
    runs.add([{"x": a}] * count, runner_name="ref")
    runs.add([{"x": a if i % 2 else b} for i in range(count)], runner_name="actual")
    path = directory / "all.json"
    parts = directory / "parts"
    runs.save(str(path))
    with IterationWriter(str(parts)) as writer:
        for row in runs.split():
            writer.append(row)
    return path, parts


def upstream(path):
    runs = RunResults.load_streaming(str(path)) if path.is_dir() else RunResults.load(str(path))
    (result,) = Comparator.compare_accuracy(
        runs, compare_func=L2CompareFunc(), check_average=True
    )
    print(json.dumps([bool(result), float(result.average_results()["x"].l2_norm)]))


def measure(path, reference, repeats):
    rss = path.parent / "rss.txt"
    command = (
        [sys.executable, __file__, "--reference", path]
        if reference
        else [CLI, "--runs", path, "--metric", "l2", "--check-average", "--json"]
    )
    command = ["/usr/bin/time", "-f", "%M", "-o", rss, *command]
    peaks = []
    for _ in range(repeats):
        output = subprocess.check_output(command, encoding="utf8")
        data = json.loads(output)
        if reference:
            passed, score = data
        else:
            passed = data["passed"]
            score = data["pairs"][0]["averages"][0]["metric"]["value"]
        peaks.append(int(rss.read_text(encoding="utf8")) / 1024)
    return data, passed, score, statistics.median(peaks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reference", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference:
        return upstream(args.reference)
    if min(args.size, args.count, args.repeats) < 1:
        parser.error("size, count and repeats must be positive")
    if not Path("/usr/bin/time").is_file() or sys.platform != "linux":
        parser.error("peak RSS requires GNU time on Linux")
    expected = 2**-18 * ((args.count + 1) // 2) / args.count
    with tempfile.TemporaryDirectory() as name:
        paths = save(Path(name), args.size, args.count)
        for reference in (False, True):
            reports = []
            for path in paths:
                report, passed, score, peak = measure(path, reference, args.repeats)
                if not passed or not math.isclose(expected, score, rel_tol=1e-7):
                    raise ValueError((passed, score, expected))
                print(
                    "Polygraphy" if reference else "MoonTensorCheck",
                    path.name,
                    f"{peak:.1f} MiB",
                )
                reports.append(report)
            if reports[0] != reports[1]:
                raise ValueError("single-file and streamed results differ")


if __name__ == "__main__":
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        main()
