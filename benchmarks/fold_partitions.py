# SPDX-License-Identifier: Apache-2.0
"""Compare partitioned constant folding end to end and verify each exported model."""

import argparse
import statistics
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from cli_timing import PROGRAMS, time_cli
from onnx import TensorProto, helper, numpy_helper


def make_graph(count):
    def port(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [4])

    nodes, outputs = [], []
    weights = [numpy_helper.from_array(np.ones(4, dtype="f"), "one")]
    for i in range(count):
        weight, bias, out = f"w{i}", f"bias{i}", f"out{i}"
        weights.append(numpy_helper.from_array(np.full(4, i, dtype="f"), weight))
        nodes.append(helper.make_node("Add", [weight, "one"], [bias], name=f"make{i}"))
        nodes.append(helper.make_node("Add", ["x", bias], [out], name=f"use{i}"))
        outputs.append(port(out))
    graph = helper.make_graph(nodes, "branches", [port("x")], outputs, weights)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


def check(path, count):
    model = onnx.load(path)
    onnx.checker.check_model(model, full_check=True)
    if len(model.graph.node) != count or len(model.graph.initializer) != count:
        raise ValueError(f"{path} did not fold all {count} independent producers")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    x = np.array([-1, 0, 0.5, 24], dtype="f")
    values = session.run([f"out{i}" for i in range(count)], {"x": x})
    if len(values) != count:
        raise ValueError("Missing graph output")
    for i, value in enumerate(values):
        np.testing.assert_array_equal(value, x + (i + 1), strict=True)


def trial(work, count, mode, repeats):
    source = work / "branches.onnx"
    onnx.save(make_graph(count), source)
    flags = [
        "surgeon",
        "sanitize",
        source,
        "--no-shape-inference",
        "--fold-constants",
        "--num-passes",
        "1",
        "--partitioning",
        mode,
        "-o",
    ]
    timings = {name: [] for name in PROGRAMS}
    for i in range(repeats + 1):
        for name in reversed(PROGRAMS) if i % 2 else PROGRAMS:
            out = work / f"{name}.onnx"
            out.unlink(missing_ok=True)
            elapsed = time_cli(name, *flags, out)
            check(out, count)
            if i:
                timings[name].append(elapsed)
    mtc = statistics.median(timings["mtc"])
    oracle = statistics.median(timings["polygraphy"])
    print(f"{mode},{count},{mtc:.3f},{oracle:.3f},{oracle / mtc:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branches", nargs="+", type=int, default=[2, 8])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.branches) <= 0 or args.repeats <= 0:
        parser.error("--branches and --repeats must be positive")
    print("mode,branches,mtc_ms,polygraphy_ms,polygraphy_over_mtc")
    with tempfile.TemporaryDirectory() as temp:
        for count in args.branches:
            for mode in ("basic", "recursive"):
                trial(Path(temp), count, mode, args.repeats)


if __name__ == "__main__":
    main()
