# SPDX-License-Identifier: Apache-2.0

"""Time host-to-host framework calls against PyTorch and real Polygraphy runners."""

import argparse
import importlib.util
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from polygraphy.logger import G_LOGGER

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "_build/native/release/build/benchmarks/benchmarks.exe"
EXAMPLES = ROOT / "examples/frameworks"
for variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "TF_NUM_INTEROP_THREADS",
):
    os.environ.setdefault(variable, "1")


def module(name):
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare(mode, path, n):
    if mode == "tf":
        path.write_bytes(module("generate").frozen(n).SerializeToString())
        return path
    return EXAMPLES / "torch_model.py"


def oracle(mode, path, n):
    if mode == "tf":
        import tensorflow as tf
        from polygraphy.backend.tf import TfRunner

        definition = tf.compat.v1.GraphDef()
        definition.ParseFromString(path.read_bytes())
        graph = tf.Graph()
        with graph.as_default():
            tf.import_graph_def(definition, name="")
        cfg = tf.compat.v1.ConfigProto(
            device_count={"GPU": 0},
            intra_op_parallelism_threads=1,
            inter_op_parallelism_threads=1,
        )
        session = tf.compat.v1.Session(graph=graph, config=cfg)
        return TfRunner((session, ["y:0", "sum:0"]))

    import torch

    model = module("torch_model").load_model().eval()
    if mode == "pyt-cuda":
        from polygraphy.backend.pyt import PytRunner
        from polygraphy.common import TensorMetadata

        return PytRunner(
            lambda: model.cuda(),
            TensorMetadata().add("x", dtype=np.float32, shape=[1, n]),
            ["y", "sum"],
        )

    # PytRunner 0.53.6 always calls cuda(). A direct eager CPU call is
    # the CPU comparator. Avoid any changes to the upstream implementation.
    class Eager:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def infer(self, feed):
            with torch.no_grad():
                x = torch.from_numpy(feed["x"])
                start = time.perf_counter()
                y, total = model(x)
                self.seconds = time.perf_counter() - start
                return {"y": y.numpy(), "sum": total.numpy()}

        def last_inference_time(self):
            return self.seconds

    return Eager()


def measure(mode, path, n, repeats):
    feed = {
        "x:0" if mode == "tf" else "x": ((np.arange(n) % 32 - 16) / 16)
        .astype("f")
        .reshape(1, -1)
    }
    wall, inner = [], []
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL), oracle(mode, path, n) as runner:
        if mode == "pyt-cuda":
            # PytRunner 0.53.6 passes these dtypes directly to NumPy.astype.
            meta = runner.get_input_metadata(use_numpy_dtypes=True)
            for name, (dtype, shape) in meta.items():
                if feed[name].dtype != dtype or tuple(shape) != feed[name].shape:
                    raise ValueError("feed differs from PytRunner signature")
        for i in range(-5, repeats):
            start = time.perf_counter_ns()
            # The 0.53.6 validator expects Polygraphy dtypes while its
            # PyTorch kernel requires NumPy dtypes. Check above instead.
            row = (
                runner.infer(feed, check_inputs=False)
                if mode == "pyt-cuda"
                else runner.infer(feed)
            )
            elapsed = (time.perf_counter_ns() - start) / 1000
            if isinstance(row, tuple):
                row, runtime = row
            else:
                runtime = runner.last_inference_time()
            if i >= 0:
                wall.append(elapsed)
                inner.append(runtime * 1e6)
    y, total = row.values()
    return {
        "wall_us": wall,
        "run_us": inner,
        "sample": [y[0, n // 16 * k] for k in range(16)] + [y[0, -1]],
        "sum": total[0],
    }


def compare(mode, root, n, repeats):
    path = prepare(mode, root / "model.pb", n)
    result = json.loads(
        subprocess.check_output(
            [BENCH, str(n), str(repeats), mode, path], text=True, timeout=180
        )
    )
    reference = measure(mode, path, n, repeats)
    for item in result:
        np.testing.assert_array_equal(item["sample"], reference["sample"])
        np.testing.assert_array_equal(item["sum"], reference["sum"])
    labels = ["MoonTensorCheck", "PackedSession"][: len(result)]
    labels.append("PyTorch eager" if mode == "pyt" else "Polygraphy")
    for label, values in zip(labels, [*result, reference], strict=True):
        medians = []
        for field in ["wall_us", "run_us"]:
            times = values[field]
            if len(times) != repeats or min(times) < 0 or not np.all(np.isfinite(times)):
                raise ValueError(f"invalid {field} timings")
            medians.append(statistics.median(times))
        print(f"{label:16} {n:9} {medians[0]:12.3f} {medians[1]:12.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=["tf", "pyt", "pyt-cuda"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[256, 65536, 1000000])
    parser.add_argument("--repeats", type=int, default=31)
    args = parser.parse_args()
    if min(*args.sizes, args.repeats) < 1:
        parser.error("sizes and repeats must be positive")
    print(
        f"{args.backend}, median of {args.repeats}, runner wall and reported session time (us)"
    )
    with tempfile.TemporaryDirectory() as root:
        for size in args.sizes:
            compare(args.backend, Path(root), size, args.repeats)


if __name__ == "__main__":
    main()
