# SPDX-License-Identifier: Apache-2.0

"""Measure sharing a replay across four criteria and optional value checks."""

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


def save(work, size, count, split):
    x = np.arange(1, size + 1, dtype=np.float64)
    candidates = []
    for offset in (0.0625, 0.125, 0.25, 0.5):
        y = x.copy()
        y[0] += offset
        candidates.append({"x": y})
    sources = [
        ("ref", [{"x": x}] * count),
        ("actual", [candidates[i % 4] for i in range(count)]),
    ]
    groups = [[source] for source in sources] if split else [sources]
    paths = []
    for i, group in enumerate(groups):
        runs = RunResults()
        for name, rows in group:
            runs.add(rows, runner_name=name)
        paths.append(Path(work, f"runs-{i}.json"))
        runs.save(str(paths[-1]))
    return paths


def upstream(paths, check_values):
    funcs = [make(bound) for _, _, _, make, bound in CRITERIA]
    runs = [RunResults.load(str(path)) for path in paths]
    if check_values and not all(Comparator.validate(runs, check_nan=True, check_inf=True)):
        raise ValueError("Polygraphy did not accept the finite benchmark inputs")
    results = Comparator.compare_accuracy(
        runs[0] if len(runs) == 1 else runs, compare_func=funcs
    )
    output = {}
    for (name, _, field, _, _), result in zip(CRITERIA, results, strict=True):
        rows = result[("ref", "actual")]
        output[name] = [(bool(r["x"]), float(getattr(r["x"], field))) for r in rows]
    print(json.dumps(output, allow_nan=False))


def grouped(args, rss):
    flags = ["--compare", "distance_metrics", "quality_metrics"]
    for name, _, _, _, bound in CRITERIA:
        flags.extend([f"--{name.replace('_', '-')}-threshold", str(bound)])
    doc, elapsed, peak = measure_json([*args, *flags], rss)
    group = doc.get("accuracy", doc)
    if (
        not doc["passed"]
        or not group["passed"]
        or group["criteria"] != [r[0] for r in CRITERIA]
    ):
        raise ValueError("unexpected group result or criterion order")
    return group["comparisons"], doc.get("validation"), elapsed, peak


def measure(tool, paths, check_values):
    rss = paths[0].with_suffix(".rss")
    if tool == "Polygraphy":
        opts = ["--validate"] if check_values else []
        return measure_json([sys.executable, __file__, *opts, "--reference", *paths], rss)
    mode = ["--runs"] if len(paths) == 1 else ["run", "--load-outputs"]
    args = [CLI, *mode, *paths, "--json"]
    if tool == "two-pass":
        validation, first, initial = measure_json([*args, "--validate", "--check-inf"], rss)
        reports, _, second, final = grouped(args, rss)
        return (reports, validation), first + second, max(initial, final)
    if tool == "joint":
        reports, validation, elapsed, peak = grouped([*args, "--validate"], rss)
        return (reports, validation), elapsed, peak
    if tool == "grouped":
        reports, _, elapsed, peak = grouped(args, rss)
        return reports, elapsed, peak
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


def validate_checks(report, count, size):
    if not report["passed"] or len(report["checks"]) != count * 2:
        raise ValueError("incorrect validation verdict or number of samples")
    for index, row in enumerate(report["checks"]):
        values = row["report"]
        (check,) = values["checks"]
        if (
            (row["iteration"], row["runner_index"]) != divmod(index, 2)
            or not values["check_nan"]
            or not values["check_inf"]
            or not values["passed"]
            or check["count"] != size
            or check["invalid"] != 0
        ):
            raise ValueError(f"invalid finite value diagnostics: {row}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--csv", type=Path, help="Save trials to a new CSV file")
    parser.add_argument(
        "--split-runners", action="store_true", help="Store each runner in a separate file"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Compare joint validation and scoring with two commands",
    )
    parser.add_argument("--reference", type=Path, nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference:
        return upstream(args.reference, args.validate)
    if min(args.size, args.count, args.repeats) < 1:
        parser.error("size, count and repeats must be positive")
    if sys.platform != "linux" or not Path("/usr/bin/time").is_file():
        parser.error("peak RSS requires GNU time on Linux")
    tools = (
        ["two-pass", "joint", "Polygraphy"]
        if args.validate
        else ["separate", "grouped", "Polygraphy"]
    )
    rows = []
    with tempfile.TemporaryDirectory() as work:
        paths = save(work, args.size, args.count, args.split_runners)
        previous = None
        for trial in range(args.repeats):
            results = {}
            shift = trial % len(tools)
            for tool in tools[shift:] + tools[:shift]:
                doc, elapsed, peak = measure(tool, paths, args.validate)
                results[tool] = doc
                rows.append((args.size, args.count, trial + 1, tool, round(elapsed, 3), peak))
            if results[tools[0]] != results[tools[1]]:
                raise ValueError("single-pass and multi-pass native reports differ")
            if previous is not None and previous != results:
                raise ValueError("results changed between trials")
            if args.validate:
                reports, checks = results["joint"]
                validate_checks(checks, args.count, args.size)
            else:
                reports = results["grouped"]
            validate(reports, results["Polygraphy"], args.count)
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
