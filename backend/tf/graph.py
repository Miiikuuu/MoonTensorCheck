# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Polygraphy backend/tf/loader.py and util.py. Normalize
# supported TensorFlow 2 sources to a GraphDef with explicit tensor names.

from pathlib import Path


def terminals(graph, all_layers=False):
    excluded = (
        "Switch",
        "FusedBatchNorm",
        "Assert",
        "NextIteration",
        "Enter",
        "LoopCond",
        "Exit",
        "Print",
        "Assign",
        "NoOp",
        "ReadVariableOp",
        "VarIsInitializedOp",
        "Const",
    )
    results = []
    controlled = {op for node in graph.get_operations() for op in node.control_inputs}
    for op in graph.get_operations():
        if not op.outputs:
            continue
        if not all_layers:
            if not (op.inputs or op.control_inputs) or op in controlled:
                continue
            if any(tensor.consumers() for tensor in op.outputs):
                continue
            if any(item in op.type for item in excluded) or any(
                ns in op.name for ns in ("while", "Assert")
            ):
                continue
        if op.outputs[0].dtype.name not in {"resource", "variant", "string"}:
            results.append(op.outputs[0].name)
    return results


def port_name(name):
    return name if ":" in name else name + ":0"


def bindings(names):
    ports = {}
    for item in names:
        alias, sep, raw = item.partition("=")
        port = port_name(raw if sep else alias)
        if not alias.strip() or (sep and not raw.strip()) or alias in ports:
            raise ValueError(f"invalid or duplicate TensorFlow binding: {item}")
        ports[alias] = port
    return ports


def import_graph(tf, definition):
    graph = tf.Graph()
    with graph.as_default():
        tf.import_graph_def(definition, name="")
    return graph


def checkpoint(tf, directory, config, session_config):
    v1 = tf.compat.v1
    name = config.get("ckpt")
    prefix = str(directory / name) if name else tf.train.latest_checkpoint(str(directory))
    if not prefix:
        raise ValueError("no TensorFlow checkpoint found, provide --ckpt NAME")
    graph = tf.Graph()
    with graph.as_default(), v1.Session(graph=graph, config=session_config) as session:
        saver = v1.train.import_meta_graph(prefix + ".meta", clear_devices=True)
        saver.restore(session, prefix)
        names = config.get("outputs")
        if names in (["*"], ["mark", "all"], ["mark all"]):
            raise ValueError("select explicit outputs when freezing a checkpoint")
        outputs = bindings(names or terminals(graph))
        if not outputs:
            raise ValueError("provide --tf-outputs for this checkpoint")
        return v1.graph_util.convert_variables_to_constants(
            session, graph.as_graph_def(), [port.rsplit(":", 1)[0] for port in outputs.values()]
        )


def keras_function(tf, path):
    model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
    specs = [
        tf.TensorSpec(t.shape, tf.as_dtype(t.dtype), name=t.name.split(":")[0])
        for t in model.inputs
    ]

    @tf.function(autograph=False)
    def invoke(*args):
        return model(args[0] if len(args) == 1 else list(args), training=False)

    fn = invoke.get_concrete_function(*specs)
    return fn, list(getattr(model, "output_names", []))


def freeze_function(tf, path, config):
    from tensorflow.python.framework.convert_to_constants import (
        convert_variables_to_constants_v2,
    )

    if config["format"] == "keras":
        function, labels = keras_function(tf, path)
    else:
        loaded = tf.saved_model.load(str(path))
        signature = config.get("signature") or "serving_default"
        if signature not in loaded.signatures:
            raise ValueError(f"saved model has no signature {signature}")
        function = loaded.signatures[signature]
        labels = (
            sorted(function.structured_outputs)
            if isinstance(function.structured_outputs, dict)
            else []
        )
    frozen = convert_variables_to_constants_v2(function)
    inputs = {t.name.rsplit(":", 1)[0]: t.name for t in frozen.inputs}
    if len(labels) != len(frozen.outputs) or len(labels) != len(set(labels)):
        labels = [t.name for t in frozen.outputs]
    outputs = dict(zip(labels, [t.name for t in frozen.outputs], strict=True))
    return frozen.graph.as_graph_def(), inputs, outputs


def load_graph(tf, config, session_config):
    path = Path(config["path"]).resolve(strict=True)
    inputs, outputs = {}, {}
    if config["format"] == "frozen":
        definition = tf.compat.v1.GraphDef()
        definition.ParseFromString(path.read_bytes())
    elif config["format"] == "checkpoint":
        definition = checkpoint(tf, path, config, session_config)
    else:
        definition, inputs, outputs = freeze_function(tf, path, config)
    for node in definition.node:
        node.device = ""
    graph = import_graph(tf, definition)
    if config.get("inputs"):
        inputs = bindings(config["inputs"])
    elif not inputs:
        inputs = {
            op.outputs[0].name: op.outputs[0].name
            for op in graph.get_operations()
            if op.type in {"Placeholder", "FIFOQueue", "FIFOQueueV2"} and op.outputs
        }
    requested = config.get("outputs")
    if requested in (["*"], ["mark", "all"], ["mark all"]):
        outputs = bindings(terminals(graph, all_layers=True))
    elif requested:
        outputs = bindings(requested)
    elif not outputs:
        outputs = bindings(terminals(graph))
    if not inputs or not outputs:
        raise ValueError(
            "provide --tf-inputs and --tf-outputs for a graph without inferred ports"
        )
    if len(set(inputs.values())) != len(inputs):
        raise ValueError("multiple inputs bound to the same TensorFlow port")
    if config["optimize"]:
        from tensorflow.python.tools.optimize_for_inference_lib import optimize_for_inference

        x = [graph.get_tensor_by_name(t) for t in inputs.values()]
        y = [graph.get_tensor_by_name(t) for t in outputs.values()]
        if any(t.value_index != 0 for t in x + y):
            raise ValueError("TensorFlow optimization requires port zero")
        definition = optimize_for_inference(
            definition,
            [t.op.name for t in x],
            [t.op.name for t in y],
            [t.dtype.as_datatype_enum for t in x],
        )
        graph = import_graph(tf, definition)
    return graph, inputs, outputs
