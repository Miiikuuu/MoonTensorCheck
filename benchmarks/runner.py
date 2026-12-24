# SPDX-License-Identifier: Apache-2.0

"""Compare warmed Runner.infer calls and their nested runtime measurements."""

import argparse
import json
import runpy
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, load_model, save_model
from polygraphy.backend.onnxrt import OnnxrtRunner
from polygraphy.logger import G_LOGGER

ROOT = Path(__file__).resolve().parents[1]
COPY_PLUGIN = ROOT / "examples/plugins/qdp/copy_plugin.py"
CLI = ROOT / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
BENCH = ROOT / "_build/native/release/build/benchmarks/benchmarks.exe"
sys.path.insert(0, str(ROOT / "examples/onnxrt"))
from generate import build  # noqa: E402


def normalization(n):
    fp = TensorProto.FLOAT
    port = helper.make_tensor_value_info
    shape = [1, 1, n]
    graph = helper.make_graph(
        [
            helper.make_node("InstanceNormalization", ["x", "scale", "bias"], ["z"]),
            helper.make_node("MeanVarianceNormalization", ["z"], ["y"], axes=[2]),
        ],
        "reference",
        [port("x", fp, shape)],
        [port("y", fp, shape)],
        [
            helper.make_tensor("scale", fp, [1], [1.5]),
            helper.make_tensor("bias", fp, [1], [0.25]),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


def upstream(backend, path, n, repeats):
    if backend in {"trt", "trt-python", "rtx"}:
        from polygraphy.backend.trt import EngineFromBytes, TrtRunner

        runner = TrtRunner(EngineFromBytes(path.read_bytes()))
    elif backend == "pluginref":
        import onnx_graphsurgeon as gs
        from polygraphy.backend.pluginref import PluginRefRunner

        runner = PluginRefRunner(gs.import_onnx(load_model(path)))
    else:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        runner = OnnxrtRunner(session)
    feed = {"x": ((np.arange(n) % 32 - 16) / 16).astype(np.float32).reshape(1, -1)}
    if backend == "pluginref":
        feed["x"] = feed["x"].reshape(1, 1, n)
    wall, run = [], []
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL), runner:
        for i in range(-5, repeats):
            t = time.perf_counter_ns()
            row = runner.infer(feed)
            elapsed = (time.perf_counter_ns() - t) / 1000
            if i >= 0:
                wall.append(elapsed)
                run.append(runner.last_inference_time() * 1e6)
    y = row["y"].ravel()
    return {
        "wall_us": wall,
        "run_us": run,
        "sample": [y[n // 16 * k] for k in range(16)] + [y[-1]],
        "sum": y.sum(dtype="d") if backend == "pluginref" else row["sum"][0],
    }


def compare(backend, path, n, repeats):
    model = normalization(n) if backend == "pluginref" else build(0.125, width=n)
    registration, trust = [], []
    if backend == "trt-python":
        model.graph.node[0].input[0] = "copy"
        model.graph.node.insert(
            0,
            helper.make_node(
                "Copy",
                ["x"],
                ["copy"],
                name="copy_input",
                domain="mtc",
                plugin_namespace="mtc",
                plugin_version="1",
                precision="float32",
            ),
        )
        model.opset_import.append(helper.make_opsetid("mtc", 1))
        registration = ["--allow-python", "--python-plugins", COPY_PLUGIN]
        trust = ["--allow-python"]
    save_model(model, path)
    if backend in {"trt", "trt-python", "rtx"}:
        suffix = "rtx" if backend == "rtx" else "engine"
        engine = path.with_suffix(f".{n}.{suffix}")
        subprocess.run(
            [CLI, "convert", path, "-o", engine, *registration],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        path = engine
    results = json.loads(
        subprocess.check_output(
            [BENCH, str(n), str(repeats), backend, path, *trust],
            cwd=ROOT if trust else None,
            text=True,
        )
    )
    oracle = upstream(backend, path, n, repeats)
    if backend == "pluginref":
        (native,) = results
        np.testing.assert_allclose(native["sample"], oracle["sample"], rtol=1e-5, atol=5e-6)
        np.testing.assert_allclose(native["sum"] / n, oracle["sum"] / n, rtol=1e-5, atol=5e-6)
        rows = [("MoonTensorCheck", native)]
    else:
        native, packed = results
        for field in ["sample", "sum"]:
            np.testing.assert_array_equal(native[field], oracle[field])
            np.testing.assert_array_equal(packed[field], oracle[field])
        rows = [("MoonTensorCheck", native), ("PackedSession", packed)]
    for label, result in [*rows, ("Polygraphy", oracle)]:
        measures = []
        for name in ["wall_us", "run_us"]:
            values = result[name]
            if len(values) != repeats or not np.all(np.isfinite(values)) or min(values) < 0:
                raise ValueError(f"Invalid {name} measurements")
            measures.append(statistics.median(values))
        print(f"{label:16} {n:9} {measures[0]:12.3f} {measures[1]:12.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--backend",
        choices=["onnxrt", "trt", "trt-python", "rtx", "pluginref"],
        default="onnxrt",
    )
    p.add_argument(
        "--allow-python", action="store_true", help="run the bundled TensorRT copy plugin"
    )
    p.add_argument("--sizes", type=int, nargs="+", default=[256, 65536, 1000000])
    p.add_argument("--repeats", type=int, default=51)
    args = p.parse_args()
    if min(*args.sizes, args.repeats) < 1:
        p.error("sizes and repeats must be positive")
    if args.allow_python != (args.backend == "trt-python"):
        p.error("use --backend trt-python and --allow-python together")
    if args.backend == "trt-python":
        runpy.run_path(str(COPY_PLUGIN))
    if args.backend == "onnxrt":
        print(
            f"ONNX Runtime {ort.__version__}, CPU, 1 intra-op thread, median of {args.repeats}"
        )
    elif args.backend == "rtx":
        from polygraphy import config

        if not config.USE_TENSORRT_RTX:
            p.error("set POLYGRAPHY_USE_TENSORRT_RTX=1 for RTX measurements")
        details = json.loads(
            subprocess.check_output([CLI, "inspect", "runtime", "--rtx", "--json"])
        )
        print(f"TensorRT-RTX {details['version']}, median of {args.repeats}")
    elif args.backend == "pluginref":
        print(
            f"InstanceNormalization + MeanVarianceNormalization, CPU, median of {args.repeats}"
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
