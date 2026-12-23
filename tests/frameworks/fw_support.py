# SPDX-License-Identifier: Apache-2.0
"""Isolated CLI sessions using real optional framework installations."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cli_support import CLI, EXAMPLES

FACTORY = EXAMPLES / "frameworks/torch_model.py"
TF_GENERATE = EXAMPLES / "frameworks/generate.py"
BINDINGS = ["--tf-inputs", "x=x:0", "--tf-outputs", "y=y:0", "sum=sum:0"]
EXACT = ["--atol", "0", "--rtol", "0"]


def invoke(*args, status=0, env=None, cwd=None, timeout=120):
    result = subprocess.run(
        list(args),
        capture_output=True,
        check=False,
        env={**os.environ, **(env or {})},
        cwd=cwd,
        timeout=timeout,
        text=True,
    )
    if result.returncode != status:
        raise AssertionError(
            f"{args!r}: {result.returncode}, expected {status}\n{result.stderr}\n{result.stdout[:900]}"
        )
    return result


def report(*args, **kwargs):
    return json.loads(invoke(CLI, *args, "--json", **kwargs).stdout)


def invalid(*args, **kwargs):
    error = invoke(CLI, *args, status=2, **kwargs).stderr
    if "error:" not in error:
        raise AssertionError(error)
    return error


class FrameworkCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.data = Path(temp.name)
        models = cls.data / "onnx"
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", models)
        cls.reference = models / "baseline.onnx"
        cls.changed = models / "changed.onnx"

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.inputs = self.root / "inputs.json"
        self.outputs = self.root / "outputs.json"

    def matched(self, result, count, pairs=1):
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["pairs"]), pairs)
        for pair in result["pairs"]:
            self.assertEqual(pair["matched"], count)
            self.assertEqual(pair["mismatched"], 0)
            self.assertEqual(pair["total"], count)
