# SPDX-License-Identifier: Apache-2.0

"""Run a single pinned Polygraphy benchmark in an isolated process."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import polygraphy
from polygraphy.common import TensorMetadata
from polygraphy.comparator import (
    Comparator,
    CosineSimilarityCompareFunc,
    DataLoader,
    IterationResult,
    L2CompareFunc,
    PsnrCompareFunc,
    RunResults,
    SimpleCompareFunc,
    SnrCompareFunc,
    TopKPostprocessFunc,
)
from polygraphy.logger import G_LOGGER

METRICS = {
    "l2": (L2CompareFunc, "l2_norm"),
    "cosine": (CosineSimilarityCompareFunc, "cosine_similarity"),
    "psnr": (PsnrCompareFunc, "psnr"),
    "snr": (SnrCompareFunc, "snr"),
}


def reference_array(size):
    # Same exact binary fractions as main.mbt, outside the timed region.
    # Chunk generation so that temporary arrays do not dominate peak RSS.
    a = np.empty(size, dtype=np.float64)
    for start in range(0, size, 16384):
        stop = min(start + 16384, size)
        i = np.arange(start, stop, dtype=np.int64)
        a[start:stop] = 1.0 + (i * 1877 % 65521) / 65536
    return a


def inputs(size):
    a = reference_array(size)
    b = np.empty_like(a)
    for start in range(0, size, 16384):
        stop = min(start + 16384, size)
        i = np.arange(start, stop, dtype=np.int64)
        b[start:stop] = a[start:stop] + (i * 887 % 65519 - 32759) / 4294967296
    return IterationResult({"x": a}, runner_name="reference"), IterationResult(
        {"x": b}, runner_name="actual"
    )


def load(path, name):
    if Path(path).suffix == ".npy":
        return IterationResult({"x": np.load(path, allow_pickle=False)}, runner_name=name)
    if Path(path).suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return IterationResult({"x": archive["x"]}, runner_name=name)
    # Adapter for the MoonTensorCheck schema used by this benchmark.
    with Path(path).open(encoding="utf8") as f:
        (x,) = json.load(f)["tensors"]
    array = np.asarray(x["data"], dtype=np.float64).reshape(x["shape"])
    return IterationResult({x["name"]: array}, runner_name=name)


def compare_files(compare, ref_path, actual_path=None):
    if actual_path is None:
        runs = RunResults.load(str(ref_path))
        return compare(runs[1][1][0], runs[0][1][0])
    reference = load(ref_path, "reference")
    actual = load(actual_path, "actual")
    return compare(actual, reference)


def topk(size, repeats):
    ref, _ = inputs(size)
    transform = TopKPostprocessFunc(10)
    samples = []
    for i in range(repeats + 1):
        # Polygraphy mutates the IterationResult. Wrap the original array
        # outside the timed region on each iteration.
        outputs = IterationResult({"x": ref["x"]})
        start = time.perf_counter_ns()
        result = transform(outputs)
        elapsed = time.perf_counter_ns() - start
        if i:
            samples.append(elapsed / 1e6)
    return {
        "samples_ms": samples,
        "indices": result["x"].tolist(),
        "numpy": np.__version__,
        "polygraphy": polygraphy.__version__,
    }


def validate(size, repeats):
    runs = RunResults()
    runs.add([{"x": reference_array(size)}], runner_name="reference")
    samples = []
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        for i in range(repeats + 1):
            start = time.perf_counter_ns()
            passed = Comparator.validate(runs, check_inf=True, check_nan=True)
            elapsed = time.perf_counter_ns() - start
            if not passed:
                raise ValueError("expected finite input")
            if i:
                samples.append(elapsed / 1e6)
    return {
        "samples_ms": samples,
        "passed": bool(passed),
        "numpy": np.__version__,
        "polygraphy": polygraphy.__version__,
    }


def compare_runs(size, repeats):
    a, b = inputs(size)
    runs = RunResults()
    runs.add([{"x": a["x"]} for _ in range(3)], runner_name="reference")
    runs.add([{"x": row["x"]} for row in (b, a, b)], runner_name="actual")
    compare = L2CompareFunc()
    samples = []
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        for i in range(repeats + 1):
            start = time.perf_counter_ns()
            (result,) = Comparator.compare_accuracy(
                runs, compare_func=compare, check_average=True
            )
            elapsed = time.perf_counter_ns() - start
            if i:
                samples.append(elapsed / 1e6)
    return {
        "samples_ms": samples,
        "passed": bool(result),
        "score": float(result.average_results()["x"].l2_norm),
        "numpy": np.__version__,
        "polygraphy": polygraphy.__version__,
    }


def generate(size, repeats):
    samples = []
    loader = DataLoader()
    loader.input_metadata = TensorMetadata().add("x", np.float64, (size,))
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        for i in range(repeats + 1):
            start = time.perf_counter_ns()
            feed = loader[0]
            elapsed = time.perf_counter_ns() - start
            if i:
                samples.append(elapsed / 1e6)
            if i == repeats:
                x = feed["x"]
                values = [float(x[size // 16 * k]) for k in range(16)] + [float(x[-1])]
            del feed
    return {
        "samples_ms": samples,
        "values": values,
        "numpy": np.__version__,
        "polygraphy": polygraphy.__version__,
    }


def run(size, repeats, mode, *paths):
    if mode == "validate":
        return validate(size, repeats)
    if mode == "generate":
        return generate(size, repeats)
    if mode == "runs":
        return compare_runs(size, repeats)
    if mode == "topk":
        return topk(size, repeats)
    stat = "elemwise" if mode == "strict" else mode
    bound = 0.0 if mode == "strict" else 1e-5
    if mode in METRICS:
        compare = METRICS[mode][0]()
    else:
        compare = SimpleCompareFunc(
            check_error_stat=stat, atol=bound, rtol=bound, error_quantile=0.99
        )
    if not paths:
        ref, actual = inputs(size)
        pair = (ref, actual) if mode in METRICS else (actual, ref)
    samples = []
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        for i in range(repeats + 1):
            start = time.perf_counter_ns()
            verdicts = compare_files(compare, *paths) if paths else compare(*pair)
            elapsed = time.perf_counter_ns() - start
            result = verdicts["x"]
            if mode not in METRICS and bool(result) != (mode != "strict"):
                raise ValueError("Unexpected Polygraphy benchmark verdict")
            if i:
                samples.append(elapsed / 1e6)
    metric = "max" if stat == "elemwise" else stat
    if mode in METRICS:
        scores = {"score": float(getattr(result, METRICS[mode][1]))}
    else:
        scores = {
            "abs_diff": float(getattr(result, f"{metric}_absdiff")),
            "rel_diff": float(getattr(result, f"{metric}_reldiff")),
        }
    return {
        "samples_ms": samples,
        "passed": bool(result),
        **scores,
        "numpy": np.__version__,
        "polygraphy": polygraphy.__version__,
    }


if __name__ == "__main__":
    print(json.dumps(run(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:]), allow_nan=False))
