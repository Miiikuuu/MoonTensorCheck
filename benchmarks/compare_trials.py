# SPDX-License-Identifier: Apache-2.0
"""Rotate process order for layout, error and finite-value checks."""

import argparse
import csv
import itertools
import json
import math
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

from run import HERE, NATIVE, measure


def upstream(side, repeats):
    import numpy as np
    from polygraphy.comparator import IterationResult, SimpleCompareFunc
    from polygraphy.logger import G_LOGGER

    count = side * side * 3
    x = np.arange(1, count + 1, dtype=np.float64).reshape(1, 3, side, side)
    expected = np.ascontiguousarray(x.transpose(0, 2, 3, 1))
    a = IterationResult({"image": expected}, runner_name="reference")
    b = IterationResult({"output/IMAGE:0": x}, runner_name="actual")
    compare = SimpleCompareFunc(check_shapes=False, atol=0, rtol=0)
    samples = []
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        for index in range(repeats + 1):
            start = time.perf_counter_ns()
            result = compare(a, b)
            elapsed = time.perf_counter_ns() - start
            if list(result) != ["image"] or not result["image"]:
                raise ValueError(f"unexpected Polygraphy verdict for {side}")
            if index:
                samples.append(elapsed / 1e6)
    print(json.dumps({"values": count, "samples_ms": samples}))


def workers(options, mode, size):
    layout = mode == "layout"
    args = [str(size), str(options.repeats)]
    jobs = {
        "mtc": [NATIVE, *args, mode],
        "polygraphy": (
            [sys.executable, Path(__file__).resolve(), "_polygraphy", *args]
            if layout
            else [sys.executable, HERE / "reference.py", *args, mode]
        ),
    }
    if options.baseline:
        jobs["baseline"] = [
            options.baseline.resolve(strict=True),
            *args,
            "layout-manual" if layout else mode,
        ]
    return jobs


def measurements(options, directory):
    for mode in options.modes:
        layout = mode == "layout"
        for size in options.sides if layout else options.sizes:
            count = 3 * size * size if layout else size
            jobs = workers(options, mode, size)
            orders = itertools.cycle(itertools.permutations(jobs))
            for trial in range(1, options.trials + 1):
                results = {}
                for name in next(orders):
                    outcome = measure(jobs[name], directory)
                    if len(outcome["samples_ms"]) != options.repeats:
                        raise ValueError(f"unexpected sample count for {name}")
                    if layout:
                        # Each worker also checks its exact comparison verdict.
                        if outcome["values"] != count:
                            raise ValueError(f"unexpected value count for {name}")
                    elif mode == "validate":
                        if outcome["passed"] is not True:
                            raise ValueError(f"{name} rejected the finite array")
                    else:
                        expected = next(iter(results.values()), outcome)
                        if outcome["passed"] != expected["passed"] or not all(
                            math.isclose(outcome[key], expected[key], rel_tol=2e-14)
                            for key in ("abs_diff", "rel_diff")
                        ):
                            raise ValueError(f"verdict or error mismatch: {mode} {size} {name}")
                    results[name] = outcome
                for position, (name, outcome) in enumerate(results.items(), 1):
                    row = {
                        "mode": mode,
                        "trial": trial,
                        "side": size if layout else "",
                        "position": position,
                        "implementation": name,
                        "repeats": options.repeats,
                        "values": count,
                        "median_us": round(1000 * outcome["median_ms"], 3),
                        "peak_mib": outcome["peak_mib"],
                    }
                    print(row, flush=True)
                    yield row


def main():
    if sys.argv[1:2] == ["_polygraphy"]:
        return upstream(int(sys.argv[2]), int(sys.argv[3]))
    parser = argparse.ArgumentParser(description=__doc__)
    modes = ["layout", "elemwise", "strict", "max", "mean", "median", "quantile"]
    parser.add_argument("--modes", nargs="+", choices=[*modes, "validate"], default=modes)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1_000_000])
    parser.add_argument("--sides", type=int, nargs="+", default=[32, 256, 512])
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument(
        "--baseline", type=Path, help="benchmark executable with the selected modes"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (
        args.trials < 1
        or not 1 <= args.repeats <= 10000
        or any(not 1 <= n <= 2**31 - 1 for n in args.sizes)
        or any(not 4 <= s <= 1024 for s in args.sides)
    ):
        parser.error(
            "use positive Int32 sizes and trials, 1..10000 repeats and sides of 4..1024"
        )
    writer = None
    with (
        tempfile.TemporaryDirectory() as directory,
        args.output.open("x", newline="") if args.output else nullcontext() as output,
    ):
        for row in measurements(args, Path(directory)):
            if output:
                if writer is None:
                    writer = csv.DictWriter(output, row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                output.flush()


if __name__ == "__main__":
    main()
