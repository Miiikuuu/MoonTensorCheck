# SPDX-License-Identifier: Apache-2.0
"""Create a small two-projection model for TensorRT weight streaming."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

WIDTH = 128


def make_graph():
    # Each column sums to one. A batch of ones therefore produces ones
    # after both projections, including on implementations that fuse Relu.
    rng = np.random.default_rng(42)
    weights = []
    for name in ["a", "b"]:
        matrix = rng.integers(-1, 2, size=(WIDTH, WIDTH)).astype(np.float32)
        matrix[-1] = 1 - matrix[:-1].sum(axis=0)
        weights.append(numpy_helper.from_array(matrix, name))

    def port(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", WIDTH])

    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "a"], ["hidden"], name="project"),
            helper.make_node("Relu", ["hidden"], ["relu"], name="activate"),
            helper.make_node("MatMul", ["relu", "b"], ["y"], name="restore"),
        ],
        "streaming",
        [port("x")],
        [port("y")],
        initializer=weights,
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    model = make_graph()
    with args.destination.open("xb") as stream:
        stream.write(model.SerializeToString())


if __name__ == "__main__":
    main()
