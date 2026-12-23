# SPDX-License-Identifier: Apache-2.0

"""Small dynamic ONNX network for reproducible TensorRT calibration."""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main(path):
    def port(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", 64])

    weights = np.random.RandomState(123).standard_normal((64, 64)).astype(np.float32) * 0.1
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["x", "w"], ["y"], name="mm"),
            helper.make_node("Relu", ["y"], ["z"], name="relu"),
        ],
        "calibrate",
        [port("x")],
        [port("z")],
        [numpy_helper.from_array(weights, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as output:
        onnx.save(model, output)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
