# SPDX-License-Identifier: Apache-2.0
"""A runtime limit controls how many indices the Range operator produces."""

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto as T
from onnx import helper as h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    port = h.make_tensor_value_info
    graph = h.make_graph(
        [
            h.make_node("Identity", ["requested"], ["limit"], name="runtime_limit"),
            h.make_node("Range", ["start", "limit", "step"], ["indices"], name="positions"),
        ],
        "bounded_range",
        [port("requested", T.INT64, [])],
        [port("indices", T.INT64, ["count"])],
        initializer=[
            h.make_tensor("start", T.INT64, [], [0]),
            h.make_tensor("step", T.INT64, [], [1]),
        ],
        value_info=[port("limit", T.INT64, [])],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model, full_check=True)
    args.path.parent.mkdir(parents=True, exist_ok=True)
    with args.path.open("xb") as handle:
        handle.write(model.SerializeToString())


if __name__ == "__main__":
    main()
