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


def trial(work, cycles, repeats):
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
        SCRIPT,
        "--save-accuracy-results",
    ]
    env = {**os.environ, "MTC_PYTHON": sys.executable}
    timings = {name: [] for name in PROGRAMS}
    for i in range(repeats + 1):
        for name in reversed(PROGRAMS) if i % 2 else PROGRAMS:
            report = work / f"{name}.json"
            report.unlink(missing_ok=True)
            ms = time_cli(name, *common, report, env=env)
            (scores,) = AccuracyResults.load(str(report))
            rows = scores[PAIR]
            if len(rows) != count or any(
                row != {"digit": True, "confidence": True} for row in rows
            ):
                raise ValueError(f"{name}: unexpected decisions in {report}")
            if i:
                timings[name].append(ms)
    mtc = statistics.median(timings["mtc"])
    upstream = statistics.median(timings["polygraphy"])
    print(f"{count},{mtc:.3f},{upstream:.3f},{upstream / mtc:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", nargs="+", type=int, default=[1, 10])
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(args.cycles) < 1 or args.repeats < 1:
        parser.error("--cycles and --repeats must be positive")
    print("samples,mtc_ms,polygraphy_ms,polygraphy_over_mtc")
    with tempfile.TemporaryDirectory() as temp, G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        for cycles in args.cycles:
            trial(Path(temp), cycles, args.repeats)


if __name__ == "__main__":
    main()
