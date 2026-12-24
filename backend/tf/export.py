# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Polygraphy backend/onnx/loader.py, OnnxFromTfGraph. Reuse the
# runner's frozen graph, thread limits, device choice and public port aliases.

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .adapter import graph_environment
    from .graph import load_graph


def export_aliases(graph, inputs, outputs):
    mapping = {}
    aliases = set()
    for alias, name in [*inputs.items(), *outputs.items()]:
        graph.get_tensor_by_name(name)
        if name in mapping and mapping[name] != alias:
            raise ValueError(f"multiple ONNX aliases for TensorFlow tensor {name}")
        if name not in mapping and alias in aliases:
            raise ValueError(f"ambiguous ONNX port alias: {alias}")
        mapping[name] = alias
        aliases.add(alias)
    for op in graph.get_operations():
        for value in op.outputs:
            if value.name not in mapping and value.name in aliases:
                raise ValueError(f"ONNX alias conflicts with internal tensor: {value.name}")
    return {name: alias for name, alias in mapping.items() if name != alias}


def export_model(settings, opset, optimize):
    tf, options = graph_environment(settings)
    import onnx
    import tf2onnx
    from tf2onnx.constants import OPSET_TO_IR_VERSION

    if opset not in OPSET_TO_IR_VERSION:
        raise ValueError(f"unsupported ONNX opset {opset} for tf2onnx {tf2onnx.__version__}")
    graph, inputs, outputs = load_graph(tf, settings, options)
    rename = export_aliases(graph, inputs, outputs)
    source, target = list(inputs.values()), list(outputs.values())
    definition = graph.as_graph_def()
    if optimize:
        # Grappler exports a MetaGraph. Use a local graph context so that
        # loading SavedModel and Keras can still use TensorFlow 2 eager mode.
        with graph.as_default():
            definition = tf2onnx.tfonnx.tf_optimize(source, target, definition)
    del graph

    with tf.Graph().as_default() as graph, tf.compat.v1.Session(graph=graph, config=options):
        tf.import_graph_def(definition, name="")
        del definition
        converted = tf2onnx.tfonnx.process_tf_graph(
            graph,
            input_names=source,
            output_names=target,
            tensors_to_rename=rename or None,
            opset=opset,
        )
        if optimize:
            converted = tf2onnx.optimizer.optimize_graph(converted)
        model = converted.make_model("model")
        del converted
    for ports, names in [(model.graph.input, inputs), (model.graph.output, outputs)]:
        actual = [value.name for value in ports]
        if actual != list(names):
            raise ValueError(
                f"converted ports {actual} do not match requested ports {list(names)}"
            )
    wire = model.SerializeToString()
    del model
    onnx.checker.check_model(wire)
    return wire


class OnnxExport:
    """One binary result on the existing worker protocol."""

    def __init__(self, request):
        self.model = export_model(request["settings"], request["opset"], request["optimize"])
        self.info = {"inputs": []}

    def infer(self, feed):
        return {"onnx": np.frombuffer(self.model, dtype=np.uint8)}, 0.0

    def close(self):
        self.model = None
