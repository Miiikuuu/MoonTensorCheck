# SPDX-License-Identifier: Apache-2.0
"""Reject invalid TensorRT network I/O settings before the optional SDK loads."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli_support import invoke


class NetworkIO(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, MTC_TRT_BRIDGE=str(self.root / "missing.so")))

    def invalid(self, *args):
        result = invoke(*args)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertNotIn("MTC_TRT_BRIDGE", result.stderr)
        self.assertFalse(list(self.root.iterdir()))

    def test_invalid_io_constraints(self):
        for options in (
            ["--tensor-datatypes", "x:float64"],
            ["--tensor-datatypes", "int8"],
            ["--tensor-datatypes", ":int8"],
            ["--tensor-datatypes", "x:fp16", "x:fp32"],
            ["--all-tensor-datatypes", "bool", "int32"],
            ["--all-tensor-datatypes", "int32", "--tensor-datatypes", "a:int8"],
            ["--tensor-formats", "x:[]"],
            ["--tensor-formats", "x:linear"],
            ["--tensor-formats", "x:[linear,none]"],
            ["--tensor-formats", "x:[linear]", "x:[chw4]"],
            ["--tensor-formats", "x:[linear]", "--all-tensor-formats", "linear"],
            ["--all-tensor-formats"],
            ["--all-tensor-formats", "hwc8", "unsupported"],
        ):
            with self.subTest(options=options):
                self.invalid("convert", "a.onnx", "-o", self.root / "out.plan", *options)
                self.invalid("inspect", "model", "a.onnx", "--trt", *options)

    def test_require_network_and_preserve_colons(self):
        for cmd in (
            ["run", "a.engine"],
            ["run", "a.onnx", "--onnxrt"],
            ["run", "a.rtx"],
            ["inspect", "runtime", "--trt"],
            ["inspect", "model", "a.plan"],
            ["inspect", "capability", "a.onnx"],
            ["template", "trt-config", "-o", self.root / "build.py"],
        ):
            with self.subTest(cmd=cmd):
                self.invalid(*cmd, "--all-tensor-formats", "linear")
        result = invoke(
            "inspect",
            "model",
            "a.onnx",
            "--trt",
            "--tensor-formats",
            "x:0:[linear, CHW2]",
            "--tensor-datatypes",
            "x:0:half",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("MTC_TRT_BRIDGE", result.stderr)
        result = invoke(
            "convert",
            "--all-tensor-datatypes",
            "float16",
            "a.onnx",
            "-o",
            self.root / "before.engine",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("MTC_TRT_BRIDGE", result.stderr)
