# SPDX-License-Identifier: Apache-2.0
"""Create the TensorFlow equivalent of examples/onnxrt/generate.py's baseline."""

import argparse
from pathlib import Path


def frozen(width=2):
    import tensorflow as tf

    graph = tf.Graph()
    with graph.as_default():
        x = tf.compat.v1.placeholder(tf.float32, [None, width], name="x")
        y = tf.nn.relu(x, name="y")
        tf.reduce_sum(y, axis=1, name="sum")
    return graph.as_graph_def()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    args = parser.parse_args()
    data = frozen().SerializeToString()
    with args.graph.open("xb") as output:
        output.write(data)


if __name__ == "__main__":
    main()
