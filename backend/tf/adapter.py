# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Polygraphy backend/tf/runner.py and loader.py for tf.compat.v1.
# The graph helpers are embedded ahead of this module by the MoonBit loader.

import contextlib
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .graph import load_graph


def exclusive(path, data):
    with path.open("xb") as output:
        try:
            output.write(data)
            output.flush()
        except BaseException:
            path.unlink(missing_ok=True)
            raise


def save_graph(v1, graph, config):
    with contextlib.ExitStack() as rollback:
        if config.get("save_pb"):
            pb = Path(config["save_pb"])
            exclusive(pb, graph.as_graph_def().SerializeToString())
            rollback.callback(pb.unlink, missing_ok=True)
        if config.get("tensorboard"):
            logs = Path(config["tensorboard"])
            logs.mkdir()
            rollback.callback(shutil.rmtree, logs)
            with graph.as_default():
                writer = v1.summary.FileWriter(str(logs), graph=graph)
                writer.close()
        rollback.pop_all()


def port(alias, tensor):
    if tensor.shape.rank is None:
        raise ValueError(f"{alias}: unknown tensor rank")
    return {"name": alias, "dtype": tensor.dtype.name, "shape": tensor.shape.as_list()}


def graph_environment(config):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if config["device"] == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    import tensorflow as tf

    device = config["device"]
    if device != "cpu":
        gpus = tf.config.list_physical_devices("GPU")
        idx = int(device.partition(":")[2] or 0)
        if idx >= len(gpus):
            raise RuntimeError(f"TensorFlow device unavailable: {device}")
        tf.config.set_visible_devices([gpus[idx]], "GPU")
    v1 = tf.compat.v1
    session_config = v1.ConfigProto(
        intra_op_parallelism_threads=config["threads"],
        inter_op_parallelism_threads=1,
        device_count={"GPU": int(device != "cpu")},
        gpu_options=v1.GPUOptions(
            per_process_gpu_memory_fraction=config["fraction"],
            allow_growth=config["growth"],
        ),
    )
    if config["xla"]:
        session_config.graph_options.optimizer_options.global_jit_level = (
            v1.OptimizerOptions.ON_1
        )
    return tf, session_config


class GraphSession:
    borrow_inputs = True

    def __init__(self, config):
        tf, session_config = graph_environment(config)
        v1 = self.v1 = tf.compat.v1
        device = config["device"]
        graph, inputs, outputs = load_graph(tf, config, session_config)
        self.inputs = {k: graph.get_tensor_by_name(v) for k, v in inputs.items()}
        self.outputs = {k: graph.get_tensor_by_name(v) for k, v in outputs.items()}
        self.info = {
            "backend": "tf",
            "version": tf.__version__,
            "device": device,
            "inputs": [port(k, v) for k, v in self.inputs.items()],
            "outputs": [port(k, v) for k, v in self.outputs.items()],
            "input_bindings": inputs,
            "output_bindings": outputs,
            "operations": len(graph.get_operations()),
        }
        self.count = 0
        self.timeline = Path(config["timeline"]) if config.get("timeline") else None
        self.session = v1.Session(graph=graph, config=session_config)
        try:
            if self.timeline is not None:
                self.timeline.mkdir(exist_ok=True)
            save_graph(v1, graph, config)
        except BaseException:
            self.close()
            raise

    def infer(self, feed):
        options = metadata = None
        if self.timeline is not None:
            options = self.v1.RunOptions(trace_level=self.v1.RunOptions.FULL_TRACE)
            metadata = self.v1.RunMetadata()
        inputs = {t: feed[k] for k, t in self.inputs.items()}
        start = time.perf_counter()
        values = self.session.run(
            self.outputs, feed_dict=inputs, options=options, run_metadata=metadata
        )
        elapsed = time.perf_counter() - start
        if self.timeline is not None:
            from tensorflow.python.client.timeline import Timeline

            trace = Timeline(metadata.step_stats).generate_chrome_trace_format()
            exclusive(self.timeline / f"run-{self.count}", trace.encode("utf-8"))
        self.count += 1
        return values, elapsed

    def close(self):
        self.session.close()


def create_session(config):
    return GraphSession(config)
