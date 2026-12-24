# SPDX-License-Identifier: Apache-2.0
"""Validate TensorFlow conversion arguments without importing TensorFlow."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli_support import invoke


class ExportOptions(unittest.TestCase):
    def test_requires_explicit_single_tensorflow_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "model.pb"
            src.write_bytes(b"not a model")
            dest = root / "output.onnx"
            help_text = invoke("convert", "--tf", "--help")
            self.assertEqual(help_text.returncode, 0)
            self.assertIn("--opset", help_text.stdout)
            with patch.dict(os.environ, MTC_TF_PYTHON=str(root / "not-installed")):
                for args in [
                    [src],
                    ["--tf", src, "--opset", "0"],
                    ["--tf", src, "--opset", "-1"],
                    ["--tf", src, "--opset", "12.5"],
                    ["--tf", src, "--opset", "11", "--opset", "13"],
                    ["--tf", src, "--no-tf2onnx-optimize", "--no-tf2onnx-optimize"],
                    ["--tf", src, "--pyt", src],
                    ["--tf", src, "--tf", src],
                    ["--tf", src, "--convert-to", "unsupported"],
                    ["--tf", src, "--json", "--json"],
                    ["--tf", src, "--convert-to", "trt", "--external-data-dir", tmp],
                    ["--tf", src, "--convert-to", "rtx", "--external-data-dir", tmp],
                    ["--tf", src, "--save-timeline", root / "traces"],
                    ["--tf", src, "--save-tensorboard", root / "events"],
                    ["--tf", src, "--save-pb", root / "copy.pb"],
                    ["--tf", src, "--external-data-dir", tmp],
                ]:
                    with self.subTest(args=args):
                        result = invoke("convert", *args, "-o", dest)
                        self.assertEqual(result.returncode, 2, result)
                        self.assertNotIn("worker", result.stderr.lower())
                        self.assertEqual(list(root.iterdir()), [src])
