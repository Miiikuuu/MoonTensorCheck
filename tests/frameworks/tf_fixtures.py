# SPDX-License-Identifier: Apache-2.0
"""Generate real TensorFlow artifacts and reference arrays in a separate process."""

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from polygraphy.backend.tf import TfRunner

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/frameworks"))
from generate import frozen  # noqa: E402


def upstream(root, definition):
    graph = tf.Graph()
    with graph.as_default():
        tf.import_graph_def(definition, name="")
    session = tf.compat.v1.Session(graph=graph)
    # Polygraphy 0.53.6 accepts an external Session. Use the TensorFlow 2
    # compatibility API to supply it without patching the upstream runner.
    with TfRunner((session, ["y:0", "sum:0"])) as runner:
        rng = np.random.RandomState(13)
        for i, batch in enumerate([1, 9, 13]):
            x = rng.uniform(-2, 2, (batch, 2)).astype("f")
            feed = {"x:0": x}
            result = runner.infer(feed)
            np.savez(root / "feeds" / f"{i}.npz", **feed)
            np.savez(root / f"expected-{i}.npz", **result)


def onnx_references(root, definition):
    """Exercise upstream's default optimizer and an unoptimized opset 17 export."""
    import onnx
    from polygraphy.backend.onnx import OnnxFromTfGraph

    graph = tf.Graph()
    with graph.as_default():
        tf.import_graph_def(definition, name="")
    for opset, optimize in [(11, True), (17, False)]:
        with graph.as_default():
            converted = OnnxFromTfGraph(
                (graph, ["y:0", "sum:0"]), opset=opset, optimize=optimize
            )()
        onnx.checker.check_model(converted)
        onnx.save(converted, root / f"poly-{opset}.onnx")


def checkpoint(root):
    graph = tf.Graph()
    with graph.as_default():
        x = tf.compat.v1.placeholder(tf.float32, [None, 2], name="x")
        scale = tf.Variable(1.0, name="scale")
        y = tf.nn.relu(x * scale, name="y")
        tf.reduce_sum(y, axis=1, name="sum")
        saver = tf.compat.v1.train.Saver()
        with tf.compat.v1.Session(graph=graph) as session:
            session.run(tf.compat.v1.global_variables_initializer())
            saver.save(session, str(root / "weights" / "demo"))


def keras(root):
    x = tf.keras.Input(shape=(2,), name="x")
    y = tf.keras.layers.Dense(
        2, kernel_initializer="identity", use_bias=False, activation="relu", name="y"
    )(x)
    total = tf.keras.layers.Dense(1, kernel_initializer="ones", use_bias=False)(y)
    total = tf.keras.layers.Reshape((), name="sum")(total)
    model = tf.keras.Model(x, [y, total])
    model.save(root / "model.keras")


def saved(root):
    class Serving(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec([None, 2], tf.float32, name="x")])
        def predict(self, x):
            y = tf.nn.relu(x)
            return {"y": y, "sum": tf.reduce_sum(y, axis=1)}

    model = Serving()
    tf.saved_model.save(model, str(root / "export"), signatures={"predict": model.predict})


def main(root):
    (root / "feeds").mkdir()
    (root / "weights").mkdir()
    definition = frozen()
    (root / "model.pb").write_bytes(definition.SerializeToString())
    upstream(root, definition)
    onnx_references(root, definition)
    checkpoint(root)
    keras(root)
    saved(root)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
