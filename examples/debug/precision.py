# SPDX-License-Identifier: Apache-2.0

"""Generate a two-layer network with a measurable FP16 rounding error."""

import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def main(path):
    def port(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [16, 16])

    network = helper.make_graph(
        [
            helper.make_node("Add", ["x", "w"], ["y"], name="add"),
            helper.make_node("Relu", ["y"], ["z"], name="relu"),
        ],
        "rounding",
        [port("x"), port("w")],
        [port("z")],
    )
    model = helper.make_model(
        network, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
    )
    onnx.checker.check_model(model)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as output:
        onnx.save(model, output)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
