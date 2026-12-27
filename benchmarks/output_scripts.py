# SPDX-License-Identifier: Apache-2.0
"""Time both CLIs on the same MNIST output callbacks and check every verdict."""

import argparse
import json
import os
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np
from cli_timing import PROGRAMS, time_cli
from polygraphy.comparator import AccuracyResults, RunResults
from polygraphy.logger import G_LOGGER
from streaming import ROOT

RECORDS = ROOT / "examples/ascend"
SCRIPT = RECORDS / "mnist_outputs.py"
PAIR = ("ort-cpu", "ascend-mixed-bfloat16")


def save(path, cycles):
    data = json.loads((RECORDS / "mnist-a3-9382.json").read_bytes())
    runners = {runner["name"]: runner for runner in data["runners"]}
    runs = RunResults()
    for name in PAIR:
        rows = []
        for sample in runners[name]["iterations"]:
            (t,) = sample["outputs"]["tensors"]
            value = np.array(t["data"], dtype=t["dtype"]).reshape(t["shape"])
            rows.append({t["name"]: value})
        runs.add(rows * cycles, runner_name=name)
    runs.save(str(path))


def checked_rows(path, count, scored):
    (scores,) = AccuracyResults.load(str(path))
    expected = "average" if scored else "per_sample"
    rows = scores[PAIR]
    if scores.aggregation != expected or len(rows) != count or not bool(scores):
        raise ValueError(f"unexpected aggregation, row count or verdict in {path}")
    if not scored:
        if any(row != {"digit": True, "confidence": True} for row in rows):
            raise ValueError(f"unexpected decisions in {path}")
        return None
    values = []
    for row in rows:
        if list(row) != ["digit", "confidence"] or not all(map(bool, row.values())):
            raise ValueError(f"unexpected scores in {path}")
        if row["digit"].l2_norm != 0 or row["digit"].thresholds.threshold != 0:
            raise ValueError(f"unexpected digit mismatch in {path}")
        if row["confidence"].thresholds.threshold != 0.002:
            raise ValueError(f"unexpected confidence threshold in {path}")
        values.append(row["confidence"].l2_norm)
    return values


def trial(work, cycles, repeats, scored):
    source = work / "mnist.json"
    save(source, cycles)
    count = 11 * cycles
    common = [
        "run",
        "--load-outputs",
        source,
        "--postprocess-func-script",
        SCRIPT,
        "--compare-func-script",
        f"{SCRIPT}:DigitDrift" if scored else SCRIPT,
    ]
    if scored:
        common.append("--check-average")
    common.append("--save-accuracy-results")
    env = {**os.environ, "MTC_PYTHON": sys.executable}
    timings = {name: [] for name in PROGRAMS}
    for i in range(repeats + 1):
        results = {}
        for name in reversed(PROGRAMS) if i % 2 else PROGRAMS:
            report = work / f"{name}.json"
            report.unlink(missing_ok=True)
            ms = time_cli(name, *common, report, env=env)
            results[name] = checked_rows(report, count, scored)
            if i:
                timings[name].append(ms)
        if results["mtc"] != results["polygraphy"]:
            raise ValueError("the CLIs saved different confidence scores")
    mtc = statistics.median(timings["mtc"])
    upstream = statistics.median(timings["polygraphy"])
    print(f"{count},{mtc:.3f},{upstream:.3f},{upstream / mtc:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", nargs="+", type=int, default=[1, 10])
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument(
        "--scores", action="store_true", help="save L2 scores and check averages"
    )
    args = parser.parse_args()
    if min(args.cycles) < 1 or args.repeats < 1:
        parser.error("--cycles and --repeats must be positive")
    print("samples,mtc_ms,polygraphy_ms,polygraphy_over_mtc")
    with tempfile.TemporaryDirectory() as temp, G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        for cycles in args.cycles:
            trial(Path(temp), cycles, args.repeats, args.scores)


if __name__ == "__main__":
    main()
