# SPDX-License-Identifier: Apache-2.0
"""Compare fresh-process TF GraphDef exports and check both with ONNX Runtime."""

import argparse
import csv
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
PORTS = ["y:0", "sum:0"]


def make_source(path, width):
    import numpy as np
    import tensorflow as tf

    with tf.Graph().as_default() as graph:
        x = tf.compat.v1.placeholder(tf.float32, [None, width], name="x")
        bias = (np.arange(width) % 17 - 8).astype(np.float32) / 16
        y = tf.nn.relu(x + bias, name="y")
        tf.reduce_sum(y, axis=1, name="sum")
        path.write_bytes(graph.as_graph_def().SerializeToString())


def polygraphy(source, target, opset):
    import onnx
    import tensorflow as tf
    from polygraphy.backend.onnx import OnnxFromTfGraph
    from polygraphy.logger import G_LOGGER

    definition = tf.compat.v1.GraphDef()
    definition.ParseFromString(source.read_bytes())
    with tf.Graph().as_default() as graph, G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        tf.import_graph_def(definition, name="")
        del definition
        model = OnnxFromTfGraph((graph, PORTS), opset=opset)()
    wire = model.SerializeToString()
    onnx.checker.check_model(wire)
    with target.open("xb") as f:
        f.write(wire)


def verify(path, width):
    import numpy as np
    import onnxruntime as ort

    config = ort.SessionOptions()
    config.intra_op_num_threads = config.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), config, providers=["CPUExecutionProvider"])
    x = (np.arange(width * 2).reshape(2, width) % 13 - 6).astype("f") / 16
    bias = (np.arange(width) % 17 - 8).astype("f") / 16
    y = np.maximum(x + bias, 0)
    if [t.name for t in session.get_outputs()] != PORTS:
        raise ValueError(f"unexpected output names or order: {path}")
    for result, expected in zip(session.run(None, {"x:0": x}), [y, y.sum(axis=1)], strict=True):
        np.testing.assert_array_equal(result, expected, strict=True)


def timed(command):
    start = time.perf_counter()
    run = subprocess.run(command, capture_output=True, timeout=180, text=True)
    elapsed = (time.perf_counter() - start) * 1000
    if run.returncode:
        raise RuntimeError(f"{command} failed\n{run.stdout}\n{run.stderr}")
    return round(elapsed, 3)


def measure(root, width, opset, trials):
    source = root / "model.pb"
    subprocess.run(
        [sys.executable, __file__, "create", source, str(width)], check=True, timeout=120
    )
    target = root / "model.onnx"
    commands = {
        "mtc": [
            CLI,
            "convert",
            "--tf",
            source,
            "--tf-outputs",
            *PORTS,
            "--opset",
            str(opset),
            "-o",
            target,
        ],
        "polygraphy": [sys.executable, __file__, "convert", source, target, str(opset)],
    }
    rows = []
    for trial in range(1, trials + 1):
        order = list(commands) if trial % 2 else list(reversed(commands))
        row = {"width": width, "opset": opset, "trial": trial, "first": order[0]}
        for name in order:
            row[name + "_ms"] = timed(commands[name])
            verify(target, width)
            target.unlink()
        rows.append(row)
        print(row, flush=True)
    print(
        "median ms",
        {k: statistics.median(r[k + "_ms"] for r in rows) for k in commands},
        flush=True,
    )
    return rows


def main():
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        os.environ[var] = "1"
    os.environ.update(
        CUDA_VISIBLE_DEVICES="-1", MTC_TF_PYTHON=sys.executable, TF_CPP_MIN_LOG_LEVEL="2"
    )
    if sys.argv[1:2] == ["create"]:
        return make_source(Path(sys.argv[2]), int(sys.argv[3]))
    if sys.argv[1:2] == ["convert"]:
        return polygraphy(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[16, 262144])
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trials <= 0 or any(n < 1 or n > 1048576 for n in args.widths):
        parser.error("use positive trials and widths from 1 through 1048576")
    rows = []
    for width in args.widths:
        with tempfile.TemporaryDirectory() as tmp:
            rows.extend(measure(Path(tmp), width, args.opset, args.trials))
    if args.output:
        with args.output.open("x", newline="") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
