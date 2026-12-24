# SPDX-License-Identifier: Apache-2.0
"""Shared inputs for cross-SDK CPU builds and optional RTX hardware tests."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cli_support import CLI, EXAMPLES

BOUNDS = [
    "--trt-min-shapes",
    "x:[1,2]",
    "--trt-opt-shapes",
    "x:[4,2]",
    "--trt-max-shapes",
    "x:[8,2]",
]
EXACT = ["--atol", "0", "--rtol", "0"]


def invoke(*argv, status=0, cwd=None):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=180, cwd=cwd)
    if result.returncode != status:
        raise AssertionError(
            f"{argv!r} exited {result.returncode}, expected {status}\n{result.stderr}\n{result.stdout}"
        )
    return result


def report(*args, status=0):
    return json.loads(invoke(CLI, *args, "--json", status=status).stdout)


def upstream(path, capabilities=None, use_gpu=False):
    if os.getenv("POLYGRAPHY_USE_TENSORRT_RTX") != "1":
        raise RuntimeError("Set POLYGRAPHY_USE_TENSORRT_RTX=1 before the test process starts")
    from polygraphy.backend.tensorrt_rtx import CreateConfigRTX
    from polygraphy.backend.trt import EngineBytesFromNetwork, NetworkFromOnnxBytes, Profile
    from polygraphy.logger import G_LOGGER

    profile = Profile().add("x", min=(1, 2), opt=(4, 2), max=(8, 2))
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        settings = CreateConfigRTX(
            compute_capabilities=capabilities, use_gpu=use_gpu, profiles=[profile]
        )
        return bytes(
            EngineBytesFromNetwork(NetworkFromOnnxBytes(path.read_bytes()), config=settings)()
        )


class RtxCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        root = Path(folder.name)
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", root / "models")
        cls.model = root / "models/baseline.onnx"
        cls.changed = root / "models/changed.onnx"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.engine = self.root / "demo.rtx"
