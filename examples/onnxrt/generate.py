# SPDX-License-Identifier: Apache-2.0

"""Generate small local ONNX models for regression testing and graph edits."""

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


def matrix_model():
    """An 8 by 4 weight matrix with eight dense groups of four."""
    fp = TensorProto.FLOAT
    port = helper.make_tensor_value_info
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "w"], ["y"], name="projection")],
        "projection",
        [port("x", fp, ["batch", 8])],
        [port("y", fp, ["batch", 4])],
        [helper.make_tensor("w", fp, [8, 4], range(1, 33))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    checker.check_model(model, full_check=True)
    return model


def affine_model():
    """Two externalizable weights and a cut between MatMul and Add."""
    model = matrix_model()
    model.graph.name = "affine"
    model.graph.node[0].output[0] = "projected"
    model.graph.initializer.append(
        helper.make_tensor("bias", TensorProto.FLOAT, [4], [0.125, -0.25, 0.5, 1.0])
    )
    model.graph.node.append(helper.make_node("Add", ["projected", "bias"], ["y"], name="add"))
    checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for the example graphs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for name, delta in [("baseline", 0), ("changed", 0.125)]:
        save_model(build(delta), args.out / f"{name}.onnx")
    foldable = build(0.0625)
    foldable.graph.initializer[0].name = "half_bias"
    foldable.graph.node.insert(
        0, helper.make_node("Add", ["half_bias", "half_bias"], ["bias"], name="make_bias")
    )
    checker.check_model(foldable, full_check=True)
    save_model(foldable, args.out / "foldable.onnx")
    save_model(matrix_model(), args.out / "matrix.onnx")
    save_model(affine_model(), args.out / "affine.onnx")


if __name__ == "__main__":
    main()
