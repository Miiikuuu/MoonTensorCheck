# SPDX-License-Identifier: Apache-2.0
"""Diagnose invalid capture settings without the optional SDK."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli_support import invoke


class CaptureArguments(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, MTC_TRT_BRIDGE=str(self.root / "absent.so")))

    def reject(self, *args):
        with self.subTest(args=args):
            result = invoke(*args)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("absent.so", result.stderr)
            self.assertFalse(list(self.root.iterdir()))

    def test_network_only_flags(self):
        for flags in [
            ["--mark-debug", "hidden"],
            ["--mark-unfused-tensors-as-debug-tensors"],
            ["--decomposable-attentions"],
        ]:
            for command in [
                ["run", "a.engine"],
                ["run", "a.onnx", "--onnxrt"],
                ["run", "a.rtx"],
                ["inspect", "model", "a.engine"],
                ["inspect", "capability", "a.onnx"],
                ["template", "trt-config", "-o", self.root / "file.py"],
            ]:
                self.reject(*command, *flags)

    def test_capture_requires_inference(self):
        for limit in ["-1", "2G", "2147483648", "1.5K", "1%", "Inf", "1KB", ""]:
            self.reject("run", "x.plan", "--debug-tensor-limit", limit)
        for command in [
            ["run", "a.onnx", "--onnxrt"],
            ["run", "a.rtx"],
            ["inspect", "model", "a.engine"],
            ["convert", "a.onnx", "-o", self.root / "file.engine"],
            ["template", "trt-config", "-o", self.root / "file.py"],
        ]:
            self.reject(*command, "--debug-tensor-limit", "16K")

    def test_empty_and_duplicate_marks(self):
        for values in [[], ["a", "a"], ["a", "--mark-debug", "a"], [" "]]:
            self.reject(
                "convert", "x.onnx", "-o", self.root / "x.engine", "--mark-debug", *values
            )
