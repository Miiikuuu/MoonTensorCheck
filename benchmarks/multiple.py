# SPDX-License-Identifier: Apache-2.0

"""Measure one replay with four criteria against four replays and Polygraphy."""

import argparse
import csv
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np
from polygraphy.comparator import (
    Comparator,
    CosineSimilarityCompareFunc,
    L2CompareFunc,
    PsnrCompareFunc,
    RunResults,
    SnrCompareFunc,
)
from polygraphy.logger import G_LOGGER
from streaming import CLI, measure_json

# The same explicit thresholds are used for each invocation and in the oracle.
CRITERIA = [
    ("l2", "l2", "l2_norm", L2CompareFunc, 1.0),
    ("cosine_similarity", "cosine", "cosine_similarity", CosineSimilarityCompareFunc, -1.0),
    ("psnr", "psnr", "psnr", PsnrCompareFunc, -60.0),
    ("snr", "snr", "snr", SnrCompareFunc, -60.0),
]


def save(path, size, count):
    x = np.arange(1, size + 1, dtype=np.float64)
    candidates = []
    for offset in (0.0625, 0.125, 0.25, 0.5):
        y = x.copy()
        y[0] += offset
        candidates.append({"x": y})
    runs = RunResults()
    runs.add([{"x": x}] * count, runner_name="ref")
    runs.add([candidates[i % 4] for i in range(count)], runner_name="actual")
    runs.save(str(path))


def upstream(path):
    funcs = [make(bound) for _, _, _, make, bound in CRITERIA]
    results = Comparator.compare_accuracy(RunResults.load(str(path)), compare_func=funcs)
    output = {}
    for (name, _, field, _, _), result in zip(CRITERIA, results, strict=True):
        rows = result[("ref", "actual")]
        output[name] = [(bool(r["x"]), float(getattr(r["x"], field))) for r in rows]
    print(json.dumps(output, allow_nan=False))


def measure(tool, path):
    rss = path.with_suffix(".rss")
    if tool == "Polygraphy":
        return measure_json([sys.executable, __file__, "--reference", path], rss)
    args = [CLI, "--runs", path, "--json"]
    if tool == "grouped":
        args.extend(["--compare", "distance_metrics", "quality_metrics"])
        for name, _, _, _, bound in CRITERIA:
            args.extend([f"--{name.replace('_', '-')}-threshold", str(bound)])
        group, elapsed, peak = measure_json(args, rss)
        if not group["passed"] or group["criteria"] != [row[0] for row in CRITERIA]:
            raise ValueError("unexpected group result or criterion order")
        return group["comparisons"], elapsed, peak
    trials = [
        measure_json([*args, "--metric", metric, "--threshold", str(bound)], rss)
        for _, metric, _, _, bound in CRITERIA
    ]
    reports, times, peaks = zip(*trials, strict=True)
    return list(reports), sum(times), max(peaks)


def validate(reports, reference, count):
    for (name, metric, _, _, bound), report in zip(CRITERIA, reports, strict=True):
        (pair,) = report["pairs"]
        if not report["passed"] or pair["total"] != count:
            raise ValueError(f"{name} did not complete all {count} iterations")
        for iteration, (passed, expected) in zip(
            pair["iterations"], reference[name], strict=True
        ):
            (check,) = iteration["checks"]
            score = check["metric"]
            if (
                check["name"] != "x"
                or score["metric"] != metric
                or score["threshold"] != bound
                or score["passed"] != passed
                or not math.isclose(score["value"], expected, abs_tol=1e-12, rel_tol=1e-10)
            ):
                raise ValueError((name, score, expected, passed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--csv", type=Path, help="Save trials to a new CSV file")
    parser.add_argument("--reference", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference:
        return upstream(args.reference)
    if min(args.size, args.count, args.repeats) < 1:
        parser.error("size, count and repeats must be positive")
    if sys.platform != "linux" or not Path("/usr/bin/time").is_file():
        parser.error("peak RSS requires GNU time on Linux")
    tools = ["separate", "grouped", "Polygraphy"]
    rows = []
    with tempfile.TemporaryDirectory() as work:
        path = Path(work, "runs.json")
        save(path, args.size, args.count)
        previous = None
        for trial in range(args.repeats):
            results = {}
            shift = trial % len(tools)
            for tool in tools[shift:] + tools[:shift]:
                doc, elapsed, peak = measure(tool, path)
                results[tool] = doc
                rows.append((args.size, args.count, trial + 1, tool, round(elapsed, 3), peak))
            if results["separate"] != results["grouped"]:
                raise ValueError("grouped and separate native reports differ")
            if previous is not None and previous != results:
                raise ValueError("results changed between trials")
            validate(results["grouped"], results["Polygraphy"], args.count)
            previous = results
    for tool in tools:
        selected = [row for row in rows if row[3] == tool]
        elapsed = statistics.median(r[4] for r in selected)
        peak = statistics.median(r[5] for r in selected) / 1024
        print(f"{tool:14} {peak:7.1f} MiB {elapsed:9.3f} ms")
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(
                ["elements", "iterations", "trial", "tool", "wall_ms", "peak_rss_kib"]
            )
            writer.writerows(rows)


if __name__ == "__main__":
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        main()
