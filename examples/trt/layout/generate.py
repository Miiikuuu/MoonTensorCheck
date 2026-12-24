# SPDX-License-Identifier: Apache-2.0
"""Build an example ONNX model using a different bias for each channel."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def add_bias(path, dims):
    def port(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, ["n", *dims])

    # Per-channel bias makes a mistaken packing order observable even
    # when the inverse conversion would otherwise mask it.
    bias = np.arange(dims[0], dtype=np.float32).reshape(*([dims[0]] + [1] * (len(dims) - 1)))
    g = helper.make_graph(
        [
            helper.make_node("Add", ["x", "bias"], ["sum"]),
            helper.make_node("Relu", ["sum"], ["y"]),
        ],
        "channel_layout",
        [port("x")],
        [port("y")],
        [numpy_helper.from_array(bias, name="bias")],
    )
    model = helper.make_model(g, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    with path.open("xb") as output:
        output.write(model.SerializeToString())
    return bias


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    add_bias(parser.parse_args().destination, (3, 91, 257))
