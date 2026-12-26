# SPDX-License-Identifier: Apache-2.0

"""Measure wall time and peak RSS for saved results or inputs in two layouts."""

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
from polygraphy.comparator import Comparator, L2CompareFunc, RunResults, StreamingDataLoader
from polygraphy.json import save_json
from polygraphy.json.serde import IterationWriter
from polygraphy.logger import G_LOGGER

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"


def save(directory, size, count, inputs):
    path = directory / "all.json"
    parts = directory / "parts"
    if inputs:
        values = np.arange(size + count - 1, dtype="float64")
        rows = [{"x": values[i : i + size]} for i in range(count)]
        save_json(rows, str(path))
        with IterationWriter(str(parts)) as writer:
            for row in rows:
                writer.append(row)
        return path, parts
    a = np.arange(size, dtype="float64")
    b = a.copy()
    b[0] += 2**-18
    runs = RunResults()
    runs.add([{"x": a}] * count, runner_name="ref")
    runs.add([{"x": a if i % 2 else b} for i in range(count)], runner_name="actual")
    runs.save(str(path))
    with IterationWriter(str(parts)) as writer:
        for row in runs.split():
            writer.append(row)
    return path, parts


def upstream(path, inputs):
    if inputs:
        summaries = []
        for i, feed in enumerate(StreamingDataLoader(str(path))):
            x = feed["x"]
            summaries.append(
                [
                    i,
                    str(x.dtype),
                    list(x.shape),
                    int(np.isfinite(x).sum()),
                    float(x.min()),
                    float(x.max()),
                    float(x.mean()),
                ]
            )
        print(json.dumps(summaries))
        return
    runs = RunResults.load_streaming(str(path)) if path.is_dir() else RunResults.load(str(path))
    (result,) = Comparator.compare_accuracy(
        runs, compare_func=L2CompareFunc(), check_average=True
    )
    print(json.dumps([bool(result), float(result.average_results()["x"].l2_norm)]))


def measure(path, executable, inputs):
    rss = path.parent / "rss.txt"
    if executable is None:
        command = [sys.executable, __file__, "--reference", path]
        if inputs:
            command.append("--inputs")
    elif inputs:
        command = [executable, "inspect", "data", path, "--all", "--json"]
    else:
        command = [executable, "--runs", path, "--metric", "l2", "--check-average", "--json"]
    return measure_json(command, rss)


def measure_json(command, rss):
    """Time a fresh process through stdout capture, then decode its JSON report."""
    start = perf_counter_ns()
    output = subprocess.check_output(
        ["/usr/bin/time", "-f", "%M", "-o", rss, *command], encoding="utf8"
    )
    elapsed = (perf_counter_ns() - start) / 1e6
    return json.loads(output), elapsed, int(rss.read_text(encoding="utf8"))


def check_results(data, reference, count):
    expected = 2**-18 * ((count + 1) // 2) / count
    if reference:
        passed, score = data
    else:
        passed = data["passed"]
        score = data["pairs"][0]["averages"][0]["metric"]["value"]
    if not passed or not math.isclose(expected, score, rel_tol=1e-7):
        raise ValueError((passed, score, expected))
    return score


def check_inputs(data, reference, count, size):
    if reference:
        summaries = data
    else:
        if data["kind"] != "inputs" or data["iteration_count"] != count or data["runner_count"]:
            raise ValueError("unexpected input report")
        summaries = []
        for row in data["samples"]:
            (tensor,) = row["tensors"]
            if tensor["name"] != "x" or tensor["count"] != size:
                raise ValueError("unexpected input tensor")
            summaries.append(
                [
                    row["iteration"],
                    tensor["dtype"],
                    tensor["shape"],
                    tensor["finite"],
                    tensor["minimum"],
                    tensor["maximum"],
                    tensor["mean"],
                ]
            )
    if len(summaries) != count:
        raise ValueError(f"expected {count} samples, got {len(summaries)}")
    for i, summary in enumerate(summaries):
        expected = [i, "float64", [size], size, i, i + size - 1]
        if summary[:-1] != expected or not math.isclose(
            summary[-1], i + (size - 1) / 2, rel_tol=1e-13
        ):
            raise ValueError((summary, expected))
    return statistics.mean(s[-1] for s in summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--inputs", action="store_true", help="Inspect all saved input batches")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--baseline", type=Path, help="Also verify and measure an older CLI")
    parser.add_argument("--csv", type=Path, help="Save individual trials to a new file")
    parser.add_argument("--reference", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.reference:
        return upstream(args.reference, args.inputs)
    if min(args.size, args.count, args.repeats) < 1:
        parser.error("size, count and repeats must be positive")
    if not Path("/usr/bin/time").is_file() or sys.platform != "linux":
        parser.error("peak RSS requires GNU time on Linux")
    tools = [("MoonTensorCheck", CLI), ("Polygraphy", None)]
    if args.baseline is not None:
        tools.insert(0, ("Baseline", args.baseline.resolve()))
    reference = {}
    rows = []
    with tempfile.TemporaryDirectory() as name:
        paths = save(Path(name), args.size, args.count, args.inputs)
        jobs = [(label, exe, path) for label, exe in tools for path in paths]
        for trial in range(args.repeats):
            # Rotate both the process and the input layout across trials.
            shift = -trial % len(jobs)
            for label, exe, path in jobs[shift:] + jobs[:shift]:
                report, elapsed, peak = measure(path, exe, args.inputs)
                if args.inputs:
                    score = check_inputs(report, exe is None, args.count, args.size)
                else:
                    score = check_results(report, exe is None, args.count)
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
                    "mean_of_means" if args.inputs else "average_l2",
                ]
            )
            writer.writerows(rows)


if __name__ == "__main__":
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        main()
