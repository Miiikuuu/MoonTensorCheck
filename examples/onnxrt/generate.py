# SPDX-License-Identifier: Apache-2.0

"""Generate two small local ONNX models for a reproducible regression test."""

import argparse
from pathlib import Path

from onnx import TensorProto, checker, helper, save_model


def build(delta, width=2):
    """Map x to Relu(x) + delta and its row sums, preserving symbolic batch."""
    shape = ["batch", width]
    port = helper.make_tensor_value_info
    fp = TensorProto.FLOAT
    graph = helper.make_graph(
        [
            helper.make_node("Relu", ["x"], ["positive"], name="relu"),
            helper.make_node("Add", ["positive", "bias"], ["y"], name="add"),
            helper.make_node("ReduceSum", ["y", "axes"], ["sum"], name="sum", keepdims=0),
        ],
        "bias_regression",
        [port("x", fp, shape)],
        [port("y", fp, shape), port("sum", fp, ["batch"])],
        [
            helper.make_tensor("bias", fp, [], [delta]),
            helper.make_tensor("axes", TensorProto.INT64, [1], [1]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    checker.check_model(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for both graphs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, delta in [("baseline", 0), ("changed", 0.125)]:
        save_model(build(delta), args.out / f"{name}.onnx")


if __name__ == "__main__":
    main()
