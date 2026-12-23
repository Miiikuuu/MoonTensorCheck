# SPDX-License-Identifier: Apache-2.0

"""Compare warmed Runner.infer calls and their nested runtime measurements."""

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnx import save_model
from polygraphy.backend.onnxrt import OnnxrtRunner
from polygraphy.logger import G_LOGGER

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
BENCH = ROOT / "_build/native/release/build/benchmarks/benchmarks.exe"
sys.path.insert(0, str(ROOT / "examples/onnxrt"))
from generate import build  # noqa: E402


def upstream(backend, path, n, repeats):
    if backend == "trt":
        from polygraphy.backend.trt import EngineFromBytes, TrtRunner

        runner = TrtRunner(EngineFromBytes(path.read_bytes()))
    else:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        runner = OnnxrtRunner(session)
    feed = {"x": ((np.arange(n) % 32 - 16) / 16).astype(np.float32).reshape(1, -1)}
    wall, run = [], []
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL), runner:
        for i in range(-5, repeats):
            t = time.perf_counter_ns()
            row = runner.infer(feed)
            elapsed = (time.perf_counter_ns() - t) / 1000
            if i >= 0:
                wall.append(elapsed)
                run.append(runner.last_inference_time() * 1e6)
    return {
        "wall_us": wall,
        "run_us": run,
        "sample": [row["y"][0, n // 16 * k] for k in range(16)] + [row["y"][0, -1]],
        "sum": row["sum"][0],
    }


def compare(backend, path, n, repeats):
    save_model(build(0.125, width=n), path)
    if backend == "trt":
        engine = path.with_suffix(f".{n}.engine")
        subprocess.run(
            [CLI, "convert", path, "-o", engine], check=True, stdout=subprocess.DEVNULL
        )
        path = engine
    native, packed = json.loads(
        subprocess.check_output([BENCH, str(n), str(repeats), backend, path], text=True)
    )
    oracle = upstream(backend, path, n, repeats)
    for field in ["sample", "sum"]:
        np.testing.assert_array_equal(native[field], oracle[field])
        np.testing.assert_array_equal(packed[field], oracle[field])
    for label, result in [
        ("MoonTensorCheck", native),
        ("PackedSession", packed),
        ("Polygraphy", oracle),
    ]:
        measures = []
        for name in ["wall_us", "run_us"]:
            values = result[name]
            if len(values) != repeats or not np.all(np.isfinite(values)) or min(values) < 0:
                raise ValueError(f"Invalid {name} measurements")
            measures.append(statistics.median(values))
        print(f"{label:16} {n:9} {measures[0]:12.3f} {measures[1]:12.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["onnxrt", "trt"], default="onnxrt")
    p.add_argument("--sizes", type=int, nargs="+", default=[256, 65536, 1000000])
    p.add_argument("--repeats", type=int, default=51)
    args = p.parse_args()
    if min(*args.sizes, args.repeats) < 1:
        p.error("sizes and repeats must be positive")
    if args.backend == "onnxrt":
        print(
            f"ONNX Runtime {ort.__version__}, CPU, 1 intra-op thread, median of {args.repeats}"
        )
    else:
        details = json.loads(
            subprocess.check_output([CLI, "inspect", "runtime", "--trt", "--json"])
        )
        print(
            f"TensorRT {details['tensorrt']}, {details['devices'][0]['name']}, median of {args.repeats}"
        )
    print(f"{'Runner':16} {'Elements':>9} {'infer (us)':>12} {'session (us)':>12}")
    with tempfile.TemporaryDirectory() as work:
        for n in args.sizes:
            compare(args.backend, Path(work) / "model.onnx", n, args.repeats)


if __name__ == "__main__":
    main()
