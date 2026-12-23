# SPDX-License-Identifier: Apache-2.0

"""Measure ONNX parse, transform and serialization on the same in-memory model."""

import argparse
import json
import statistics
import subprocess
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from polygraphy.backend.onnx import ExtractSubgraph, OnnxFromBytes
from polygraphy.common import TensorMetadata
from polygraphy.logger import G_LOGGER
from polygraphy.tools.sparse import SparsityPruner

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "_build/native/release/build/benchmarks/benchmarks.exe"


def generate(elements):
    width = elements // 256
    values = np.random.default_rng(31).normal(size=(256, width)).astype("f")
    node, port = helper.make_node, helper.make_tensor_value_info
    graph = helper.make_graph(
        [node("MatMul", ["x", "w"], ["mid"]), node("Relu", ["mid"], ["y"])],
        "matmul",
        [port("x", TensorProto.FLOAT, ["batch", 256])],
        [port("y", TensorProto.FLOAT, ["batch", width])],
        [numpy_helper.from_array(values, "w")],
        value_info=[port("mid", TensorProto.FLOAT, ["batch", width])],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    ).SerializeToString()


def upstream(source, mode, meta):
    model = OnnxFromBytes(source)()
    if mode == "extract":
        model = ExtractSubgraph(model, output_metadata=meta)()
    else:
        model = SparsityPruner(model).prune()
    return model.SerializeToString()


def check(data, expected, mode):
    native = onnx.load_from_string(data)
    oracle = onnx.load_from_string(expected)
    for graph in (native, oracle):
        onnx.checker.check_model(graph, full_check=True)
        if len(graph.graph.initializer) != 1:
            raise ValueError("unexpected initializer count")
        ops = [n.op_type for n in graph.graph.node]
        if ops != (["MatMul"] if mode == "extract" else ["MatMul", "Relu"]):
            raise ValueError(f"unexpected graph operators: {ops}")
    for key in ("input", "output"):
        if getattr(native.graph, key) != getattr(oracle.graph, key):
            raise ValueError(f"mismatched {key} metadata")
    np.testing.assert_array_equal(
        numpy_helper.to_array(native.graph.initializer[0]),
        numpy_helper.to_array(oracle.graph.initializer[0]),
        strict=True,
    )


def compare(work, elements, mode, repeats):
    source = generate(elements)
    src, dst = work / "source.onnx", work / f"{mode}-{elements}.onnx"
    src.write_bytes(source)
    native = json.loads(
        subprocess.check_output([BENCH, str(elements), str(repeats), mode, src, dst], text=True)
    )
    meta = TensorMetadata().add("mid", np.float32, ("batch", elements // 256))
    samples = []
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL), warnings.catch_warnings():
        # Polygraphy uses a float64 maximum sentinel with float32 values.
        warnings.filterwarnings(
            "ignore",
            "overflow encountered in cast",
            RuntimeWarning,
            module=r"polygraphy\.tools\.sparse",
        )
        for i in range(-1, repeats):
            start = time.perf_counter_ns()
            result = upstream(source, mode, meta)
            ms = (time.perf_counter_ns() - start) / 1e6
            if i >= 0:
                samples.append(ms)
            if i == repeats - 1:
                check(dst.read_bytes(), result, mode)
            del result
    for series in (native, samples):
        if len(series) != repeats or not np.all(np.isfinite(series)) or min(series) < 0:
            raise ValueError("invalid benchmark samples")
    print(
        f"{mode:10} {elements:10} {statistics.median(native):12.3f} {statistics.median(samples):12.3f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096, 65536])
    parser.add_argument(
        "--modes", nargs="+", choices=["extract", "prune"], default=["extract", "prune"]
    )
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats <= 0 or any(n <= 0 or n % 256 for n in args.sizes):
        parser.error("expected positive repeats and positive sizes divisible by 256")
    print(f"ONNX {onnx.__version__}, float32, median of {args.repeats}, milliseconds")
    print(f"{'Mode':10} {'Weights':>10} {'MoonBit':>12} {'Polygraphy':>12}")
    with tempfile.TemporaryDirectory() as tmp:
        for n in dict.fromkeys(args.sizes):
            for mode in dict.fromkeys(args.modes):
                compare(Path(tmp), n, mode, args.repeats)


if __name__ == "__main__":
    main()
