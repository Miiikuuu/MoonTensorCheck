# SPDX-License-Identifier: Apache-2.0
"""Explicit opt-in PyTorch CUDA parity check with an unmodified PytRunner."""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from fw_support import FACTORY, report
from polygraphy.backend.pyt import PytRunner
from polygraphy.common import TensorMetadata
from polygraphy.json import load_json

sys.path.insert(0, str(FACTORY.parent))
from torch_model import load_model  # noqa: E402


def check(root, stream):
    inputs = root / ("feeds" if stream else "feeds.json")
    outputs = root / ("results" if stream else "results.json")
    args = [
        "run",
        "--pyt",
        FACTORY,
        "--pyt-device",
        "cuda:0",
        "--input-shapes",
        "x:[8193,2]",
        "--range",
        "-4",
        "3",
        "--iterations",
        "4",
        "--save-inputs",
        inputs,
        "--save-outputs",
        outputs,
        "--polygraphy",
        "--validate",
    ]
    if stream:
        args.append("--stream")
    else:
        args.extend(["--warm-up", "2"])
    result = report(*args)
    if not result["passed"]:
        raise AssertionError(result)
    if stream:
        feeds = [load_json(str(path)) for path in sorted(inputs.iterdir())]
        actual = [load_json(str(path))["pyt-0"][0] for path in sorted(outputs.iterdir())]
    else:
        feeds = load_json(str(inputs))
        actual = load_json(str(outputs))["pyt-0"]
    if len(feeds) != 4:
        raise AssertionError(f"expected four feeds, got {len(feeds)}")
    metadata = TensorMetadata().add("x", dtype=np.float32, shape=[8193, 2])
    with PytRunner(lambda: load_model().cuda(), metadata, ["y", "sum"]) as oracle:
        # See benchmarks/frameworks.py for the 0.53.6 NumPy dtype convention.
        oracle.get_input_metadata(use_numpy_dtypes=True)
        for feed, row in zip(feeds, actual, strict=True):
            if (
                list(feed) != ["x"]
                or feed["x"].shape != (8193, 2)
                or feed["x"].dtype != np.float32
            ):
                raise AssertionError("bad PyTorch input contract")
            expected = oracle.infer(feed, check_inputs=False)
            if isinstance(expected, tuple):
                expected = expected[0]
            if list(row) != list(expected) or not row.runtime > 0:
                raise AssertionError("invalid outputs or runtime")
            for key, array in expected.items():
                np.testing.assert_array_equal(row[key], array, strict=True)
    print(f"PyTorch CUDA {torch.__version__}, stream={stream}, {len(feeds)} exact pairs")


if __name__ == "__main__":
    for streaming in [False, True]:
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp), streaming)
