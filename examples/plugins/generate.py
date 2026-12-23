# SPDX-License-Identifier: Apache-2.0

"""Generate a graph supported by both PluginRef and ONNX Runtime."""

import argparse
from pathlib import Path

from onnx import TensorProto, checker, helper, save_model


def normalization():
    fp = TensorProto.FLOAT
    shape = ["batch", 3, 4, 5]
    port = helper.make_tensor_value_info
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["x"], ["copy"], name="identity"),
            helper.make_node(
                "InstanceNormalization",
                ["copy", "scale", "bias"],
                ["normalized"],
                epsilon=0.0001,
                name="instance",
            ),
            helper.make_node(
                "MeanVarianceNormalization",
                ["normalized"],
                ["y"],
                axes=[0, 2, 3],
                name="center",
            ),
        ],
        "normalization",
        [port("x", fp, shape)],
        [port("normalized", fp, shape), port("y", fp, shape)],
        [
            helper.make_tensor("scale", fp, [3], [1.5, -0.75, 2.0]),
            helper.make_tensor("bias", fp, [3], [0.25, 0.5, -0.125]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    checker.check_model(model, full_check=True)
    return model


def activations():
    port = helper.make_tensor_value_info
    shape = ["batch", 32]
    nodes = []
    for i, (source, target, slope) in enumerate([("x", "h", 0.25), ("h", "y", 0.125)]):
        middle = f"copy_{i}"
        nodes.append(helper.make_node("Identity", [source], [middle], name=middle))
        nodes.append(
            helper.make_node("LeakyRelu", [middle], [target], name=f"act_{i}", alpha=slope)
        )
    graph = helper.make_graph(
        nodes,
        "activations",
        [port("x", TensorProto.FLOAT, shape)],
        [port(k, TensorProto.FLOAT, shape) for k in ["h", "y"]],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    save_model(normalization(), args.root / "normalization.onnx")
    save_model(activations(), args.root / "activations.onnx")


if __name__ == "__main__":
    main()
