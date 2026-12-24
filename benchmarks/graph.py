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
from polygraphy.backend.onnx import ExtractSubgraph, OnnxFromBytes, SetUpperBound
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


def dynamic_ranges(count):
    scalar = TensorProto.INT64
    node, port = helper.make_node, helper.make_tensor_value_info
    nodes, values, outputs = [], [], []
    for index in range(count):
        control = f"limit_{index}"
        output = f"range_{index}"
        nodes.extend(
            [
                node("Identity", ["requested"], [control], name=f"control_{index}"),
                node("Range", ["start", control, "step"], [output], name=f"positions_{index}"),
            ]
        )
        values.append(port(control, scalar, []))
        outputs.append(port(output, scalar, [f"length_{index}"]))
    graph = helper.make_graph(
        nodes,
        "dynamic_ranges",
        [port("requested", scalar, [])],
        outputs,
        initializer=[
            helper.make_tensor("start", scalar, [], [0]),
            helper.make_tensor("step", scalar, [], [1]),
        ],
        value_info=values,
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    ).SerializeToString()


def check_bounds(graph):
    controls = len(graph.output)
    if len(graph.node) != controls * 3 or len(graph.initializer) != controls + 2:
        raise ValueError("expected one new bound per output")
    producers = {output: node for node in graph.node for output in node.output}
    weights = {tensor.name: tensor for tensor in graph.initializer}
    for port in graph.output:
        op = producers[port.name]
        bound = producers[op.input[1]]
        if op.op_type != "Range" or bound.op_type != "Min":
            raise ValueError(f"{port.name}: missing bound")
        if producers[bound.input[0]].op_type != "Identity":
            raise ValueError(f"{port.name}: invalid control")
        cap = numpy_helper.to_array(weights[bound.input[1]])
        np.testing.assert_array_equal(cap, np.array(64, dtype=np.int64), strict=True)


def upstream(source, mode, meta):
    model = OnnxFromBytes(source)()
    if mode == "extract":
        model = ExtractSubgraph(model, output_metadata=meta)()
    elif mode == "bounds":
        model = SetUpperBound(model, 64)()
    else:
        model = SparsityPruner(model).prune()
    return model.SerializeToString()


def check(data, expected, mode):
    native = onnx.load_from_string(data)
    oracle = onnx.load_from_string(expected)
    if mode == "bounds":
        # Polygraphy 0.53.6 appends Min after its consumers. Sort only
        # its result, outside the timed call, for the strict ONNX checker.
        import onnx_graphsurgeon as gs

        oracle = gs.export_onnx(gs.import_onnx(oracle).toposort())
    for graph in (native, oracle):
        onnx.checker.check_model(graph, full_check=True)
        if mode == "bounds":
            check_bounds(graph.graph)
            continue
        if len(graph.graph.initializer) != 1:
            raise ValueError("unexpected initializer count")
        ops = [n.op_type for n in graph.graph.node]
        if ops != (["MatMul"] if mode == "extract" else ["MatMul", "Relu"]):
            raise ValueError(f"unexpected graph operators: {ops}")
    for key in ("input", "output"):
        if getattr(native.graph, key) != getattr(oracle.graph, key):
            raise ValueError(f"mismatched {key} metadata")
    if mode == "bounds":
        return
    np.testing.assert_array_equal(
        numpy_helper.to_array(native.graph.initializer[0]),
        numpy_helper.to_array(oracle.graph.initializer[0]),
        strict=True,
    )


def compare(work, elements, mode, repeats, baseline, trial):
    source = dynamic_ranges(elements) if mode == "bounds" else generate(elements)
    src = work / "source.onnx"
    src.write_bytes(source)
    executables = [("MoonBit", BENCH)]
    if baseline is not None:
        executables.insert(0, ("Baseline", baseline))
    if trial % 2 == 0:
        executables.reverse()
    timings, outputs = {}, []
    for label, exe in executables:
        dst = work / f"{mode}-{elements}-{label}.onnx"
        timings[label] = json.loads(
            subprocess.check_output(
                [exe, str(elements), str(repeats), mode, src, dst], text=True
            )
        )
        outputs.append(dst)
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
                for dst in outputs:
                    check(dst.read_bytes(), result, mode)
            del result
    timings["Polygraphy"] = samples
    for series in timings.values():
        if len(series) != repeats or not np.all(np.isfinite(series)) or min(series) < 0:
            raise ValueError("invalid benchmark samples")
    return {key: statistics.median(series) for key, series in timings.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096, 65536])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["extract", "prune", "bounds"],
        default=["extract", "prune"],
    )
    parser.add_argument(
        "--controls",
        nargs="+",
        type=int,
        default=[16, 128, 512],
        help="Number of runtime size controls for bounds mode",
    )
    parser.add_argument(
        "--baseline", type=Path, help="Trusted benchmark executable for a second build"
    )
    parser.add_argument(
        "--trials", type=int, default=1, help="Alternate native build order between trials"
    )
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats <= 0 or any(n <= 0 or n % 256 for n in args.sizes):
        parser.error("expected positive repeats and positive sizes divisible by 256")
    if args.trials <= 0:
        parser.error("trials must be positive")
    if args.baseline is not None:
        args.baseline = args.baseline.resolve(strict=True)
    if min(args.controls) <= 0:
        parser.error("controls must be positive")
    print(f"ONNX {onnx.__version__}, median of {args.repeats}, milliseconds")
    labels = ["MoonBit", "Polygraphy"]
    if args.baseline:
        labels.insert(0, "Baseline")
    print(f"{'Mode':10} {'Count':>10} " + " ".join(f"{s:>12}" for s in labels))
    for trial in range(1, args.trials + 1):
        if args.trials > 1:
            print(f"Trial {trial}")
        with tempfile.TemporaryDirectory() as tmp:
            for mode in dict.fromkeys(args.modes):
                for n in dict.fromkeys(args.controls if mode == "bounds" else args.sizes):
                    ms = compare(Path(tmp), n, mode, args.repeats, args.baseline, trial)
                    print(
                        f"{mode:10} {n:10} " + " ".join(f"{ms[k]:12.3f}" for k in labels),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
