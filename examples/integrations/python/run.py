# SPDX-License-Identifier: Apache-2.0
"""Run a CPU integration, save its outputs and verify a realistic regression."""

import argparse
import math
from pathlib import Path

import numpy as np
from gate import compare
from replay import CASES, check_verdict


def run_case(case, folder, mnist):
    if case == "sklearn-onnx":
        from sklearn_export import run
    elif case == "xgboost":
        from xgboost_reload import run
    elif case == "scipy-opencv":
        from scipy_sobel import run
    else:
        from opencv_mnist import run

        return run(mnist)
    return run(folder)


def check_polygraphy(name, reference, actual, atol, stats):
    from polygraphy.comparator import IterationResult, SimpleCompareFunc
    from polygraphy.logger import G_LOGGER

    # The second operand is Polygraphy's reference. Compare in double precision
    # so that mixed FP32/FP64 margins have the same arithmetic on both sides.
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        result = SimpleCompareFunc(atol=atol, rtol=0.0)(
            IterationResult({name: np.ascontiguousarray(actual)}, runner_name="actual"),
            IterationResult({name: np.ascontiguousarray(reference)}, runner_name="reference"),
        )[name]
    if bool(result) != (stats["mismatches"] == 0) or not math.isclose(
        result.max_absdiff, stats["max_abs_diff"], rel_tol=1e-12
    ):
        raise ValueError(f"Polygraphy disagrees on {name}")


def verify(folder, report, atol, exact, polygraphy):
    """Check the saved operands instead of trusting the in-memory predictions."""
    with (
        np.load(folder / "reference.npz", allow_pickle=False) as expected,
        np.load(folder / "actual.npz", allow_pickle=False) as observed,
    ):
        names = [item["name"] for item in report["checks"]]
        if sorted(names) != sorted(expected.files) or set(names) != set(observed.files):
            raise ValueError(f"Output names disagree in {folder}")
        for item in report["checks"]:
            name = item["name"]
            reference = expected[name].astype(np.float64)
            actual = observed[name].astype(np.float64)
            if reference.shape != actual.shape or not reference.size:
                raise ValueError(f"Unexpected shape for {name}")
            diff = np.abs(actual - reference)
            bound = 0.0 if name in exact else atol
            mismatches = int(np.count_nonzero(diff > bound))
            stats = item["stats"]
            if (
                not np.isfinite(diff).all()
                or stats["count"] != diff.size
                or stats["mismatches"] != mismatches
                or item["status"] != ("mismatch" if mismatches else "pass")
                or not math.isclose(stats["max_abs_diff"], float(diff.max()), rel_tol=1e-12)
                or stats["max_abs_index"] != list(np.unravel_index(diff.argmax(), diff.shape))
            ):
                raise ValueError(f"NumPy disagrees on {name} in {folder}")
            if polygraphy:
                check_polygraphy(name, reference, actual, bound, stats)
            print(
                f"{folder.name}/{name}: {mismatches}/{diff.size} mismatches, max abs {diff.max():.8g}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--mtc", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="A new directory")
    parser.add_argument("--mnist-run", type=Path, help="Run directory from onnxruntime-mnist")
    parser.add_argument("--compare-polygraphy", action="store_true")
    args = parser.parse_args()
    if (args.case == "opencv-mnist") != (args.mnist_run is not None):
        parser.error("--mnist-run is required for opencv-mnist only")
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.mkdir(parents=True)
    expected, actual, control = run_case(args.case, args.output, args.mnist_run)
    case = CASES[args.case]
    for name, values in [("baseline", actual), ("control", control)]:
        folder = args.output / name
        report = compare(
            args.mtc.resolve(), folder, expected, values, atol=case.atol, exact=case.exact
        )
        check_verdict(folder, case, report)
        verify(folder, report, case.atol, case.exact, args.compare_polygraphy)
    print(f"{args.case}: baseline passed, control rejected at {case.first_failure}")


if __name__ == "__main__":
    main()
