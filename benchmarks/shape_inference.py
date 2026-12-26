# SPDX-License-Identifier: Apache-2.0
"""Compare static and sampled shape inference on a graph with a data-dependent output."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from cli_timing import time_exports
from onnx import TensorProto as T
from onnx import helper as h
from polygraphy.json import save_json


def chain(depth):
    nodes = [h.make_node("Neg", [f"x{i}"], [f"x{i + 1}"], name=f"neg{i}") for i in range(depth)]
    nodes.append(h.make_node("NonZero", [f"x{depth}"], ["indices"], name="locate"))
    graph = h.make_graph(
        nodes,
        "nonzero",
        [h.make_tensor_value_info("x0", T.FLOAT, ["batch", 4])],
        [h.make_tensor_value_info("indices", T.INT64, [2, None])],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)


def check(path, mode, depth, sample):
    onnx.checker.check_model(path, full_check=True)
    graph = onnx.load(path).graph
    (start,) = graph.input
    (end,) = graph.output
    cut = depth // 2 if mode == "extract" else 0
    if start.name != f"x{cut}" or end.name != "indices" or len(graph.node) != depth - cut + 1:
        raise ValueError(f"Unexpected graph boundaries in {path}")
    expected = np.stack(np.nonzero(sample)).astype(np.int64)
    batch = "batch" if mode == "static" else len(sample)
    expected_type = h.make_tensor_value_info("x", T.FLOAT, [batch, 4]).type
    if start.type != expected_type:
        raise ValueError(f"Incorrect input contract in {path}")
    if mode != "extract":
        values = {t.name: t.type for t in graph.value_info}
        if any(values.get(f"x{i}") != expected_type for i in range(1, depth + 1)):
            raise ValueError(f"Incorrect intermediate contract in {path}")
    rank, count = end.type.tensor_type.shape.dim
    if rank.dim_value != 2 or end.type.tensor_type.elem_type != T.INT64:
        raise ValueError(f"Expected int64 coordinates for a matrix in {path}")
    if mode == "static":
        if count.HasField("dim_value"):
            raise ValueError(f"A static pass cannot know the nonzero count in {path}")
    elif count.dim_value != expected.shape[1]:
        raise ValueError(f"Incorrect sampled nonzero count in {path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    feed = -sample if cut % 2 else sample
    (actual,) = session.run(None, {start.name: feed})
    np.testing.assert_array_equal(actual, expected, strict=True)


def trial(work, depth, repeats):
    src, feeds = work / "chain.onnx", work / "sample.json"
    sample = np.array([[1, 0, -1, 0], [2, 3, 0, 4], [0, 0, 0, 0]], dtype="f")
    onnx.save(chain(depth), src)
    save_json([{"x0": sample}], str(feeds))
    for mode in ("static", "sample", "extract"):
        flags = ["surgeon", "extract" if mode == "extract" else "sanitize", src]
        if mode == "static":
            flags += ["--no-onnxruntime-shape-inference"]
        else:
            flags += ["--force-fallback-shape-inference", "--load-inputs", feeds]
            if mode == "extract":
                flags += ["--inputs", f"x{depth // 2}:auto:auto"]
        mtc, oracle = time_exports(
            work, flags, repeats, lambda path, mode=mode: check(path, mode, depth, sample)
        )
        print(f"{mode},{depth},{mtc:.3f},{oracle:.3f},{oracle / mtc:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depths", nargs="+", type=int, default=[4, 64])
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if min(args.depths) < 2 or args.repeats <= 0:
        parser.error("depths must be at least 2 and repeats must be positive")
    print("mode,depth,mtc_ms,polygraphy_ms,polygraphy_over_mtc")
    with tempfile.TemporaryDirectory() as folder:
        for depth in args.depths:
            trial(Path(folder), depth, args.repeats)


if __name__ == "__main__":
    main()
