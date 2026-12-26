# SPDX-License-Identifier: Apache-2.0

"""Measure wall time and peak RSS for the same saved results in two layouts."""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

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


def measure(path, executable):
    rss = path.parent / "rss.txt"
    command = (
        [sys.executable, __file__, "--reference", path]
        if executable is None
        else [executable, "--runs", path, "--metric", "l2", "--check-average", "--json"]
    )
    start = perf_counter_ns()
    output = subprocess.check_output(
        ["/usr/bin/time", "-f", "%M", "-o", rss, *command], encoding="utf8"
    )
    elapsed = (perf_counter_ns() - start) / 1e6
    data = json.loads(output)
    if executable is None:
        passed, score = data
    else:
        passed = data["passed"]
        score = data["pairs"][0]["averages"][0]["metric"]["value"]
    return data, passed, score, elapsed, int(rss.read_text(encoding="utf8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--baseline", type=Path, help="Also verify and measure an older CLI")
    parser.add_argument("--csv", type=Path, help="Save individual trials to a new file")
    parser.add_argument("--reference", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference:
        return upstream(args.reference)
    if min(args.size, args.count, args.repeats) < 1:
        parser.error("size, count and repeats must be positive")
    if not Path("/usr/bin/time").is_file() or sys.platform != "linux":
        parser.error("peak RSS requires GNU time on Linux")
    expected = 2**-18 * ((args.count + 1) // 2) / args.count
    tools = [("MoonTensorCheck", CLI), ("Polygraphy", None)]
    if args.baseline is not None:
        tools.insert(0, ("Baseline", args.baseline.resolve()))
    reference = {}
    rows = []
    with tempfile.TemporaryDirectory() as name:
        paths = save(Path(name), args.size, args.count)
        jobs = [(label, exe, path) for label, exe in tools for path in paths]
        for trial in range(args.repeats):
            # Rotate both the process and the input layout across trials.
            shift = -trial % len(jobs)
            for label, exe, path in jobs[shift:] + jobs[:shift]:
                report, passed, score, elapsed, peak = measure(path, exe)
                if not passed or not math.isclose(expected, score, rel_tol=1e-7):
                    raise ValueError((label, path.name, passed, score, expected))
                if reference.setdefault(exe is None, report) != report:
                    raise ValueError(
                        f"{label} report changed across files, trials or CLI versions"
                    )
                rows.append(
                    (
                        args.size,
                        args.count,
                        trial + 1,
                        label,
                        path.name,
                        round(elapsed, 3),
                        peak,
                        score,
                    )
                )
        for label, _, path in jobs:
            selected = [r for r in rows if r[3:5] == (label, path.name)]
            elapsed = statistics.median(r[5] for r in selected)
            peak = statistics.median(r[6] for r in selected) / 1024
            print(f"{label:18} {path.name:10} {peak:7.1f} MiB {elapsed:9.3f} ms")
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(
                [
                    "elements",
                    "iterations",
                    "trial",
                    "tool",
                    "layout",
                    "wall_ms",
                    "peak_kib",
                    "average_l2",
                ]
            )
            writer.writerows(rows)


if __name__ == "__main__":
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        main()
