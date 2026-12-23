# SPDX-License-Identifier: Apache-2.0

"""Run opt-in SDK checks on a real device. Missing components must fail."""

import json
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
    "x:[64,2]",
]
EXACT = ["--atol", "0", "--rtol", "0"]


def invoke(*args, status=0, directory=None):
    result = subprocess.run(
        args, cwd=directory, check=False, capture_output=True, text=True, timeout=180
    )
    if result.returncode != status:
        raise AssertionError(
            f"{args!r} returned {result.returncode}, expected {status}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result


def upstream(*args):
    return invoke(
        sys.executable,
        "-c",
        "from polygraphy.tools import main; raise SystemExit(main())",
        *args,
    )


def call(*args, status=0):
    result = invoke(CLI, *args, status=status)
    return result.stdout if status == 0 else result.stderr


def report(*args, status=0):
    return json.loads(invoke(CLI, *args, "--json", status=status).stdout)


class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        root = Path(work.name)
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", root / "models")
        cls.model = root / "models/baseline.onnx"
        cls.changed = root / "models/changed.onnx"
        cls.engine = root / "model.engine"
        cls.cache = root / "timings.bin"
        cls.build = report(
            "convert",
            cls.model,
            "--convert-to",
            "trt",
            "-o",
            cls.engine,
            *BOUNDS,
            "--save-timing-cache",
            cls.cache,
            "--memory-pool-limit",
            "workspace:128M",
        )

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def assert_exact(self, result, count):
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["pairs"]), 1)
        pair = result["pairs"][0]
        self.assertEqual(pair["matched"], count)
        self.assertEqual(pair["total"], count)
        self.assertEqual(pair["mismatched"], 0)
