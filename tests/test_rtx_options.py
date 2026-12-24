# SPDX-License-Identifier: Apache-2.0
"""RTX argument validation must not rely on Python, TensorRT or a GPU."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from cli_support import CLI


class RtxOptions(unittest.TestCase):
    def check(self, *args, status=2):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sentinel = root / "interpreter"
            sentinel.write_text("#!/bin/sh\ntouch started\nexit 99\n", encoding="utf8")
            sentinel.chmod(0o700)
            proc = subprocess.run(
                [CLI, *args],
                env={**os.environ, "MTC_RTX_PYTHON": str(sentinel)},
                cwd=root,
                text=True,
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, status, proc.stderr + proc.stdout)
            self.assertEqual(list(root.iterdir()), [sentinel], proc.stderr)
            return proc.stdout if status == 0 else proc.stderr

    def test_help_and_exclusive_targets(self):
        help_text = self.check("convert", "--convert-to", "rtx", "--help", status=0)
        self.assertIn("--compute-capabilities", help_text)
        self.assertIn("--rtx", self.check("run", "--help", status=0))
        for options in [
            ["--use-gpu", "--compute-capabilities", "8.9"],
            ["--compute-capabilities", "8.9", "8.9"],
            ["--compute-capabilities", "89"],
            ["--compute-capabilities", "0.9"],
            ["--compute-capabilities", "8.10"],
            ["--compute-capabilities", "8.x"],
            ["--use-gpu", "--use-gpu"],
            ["--rtx-timeout-ms", "0"],
            ["--optimization-profile", "1"],
            ["--fp16"],
            ["--load-runtime-cache", "cache"],
            ["--trt-opt-shapes", "x:[4]", "--trt-min-shapes", "x:[8]"],
        ]:
            with self.subTest(options=options):
                self.check("convert", "a.onnx", "-o", "model.rtx", *options)

    def test_no_ignored_options_or_artifact_collisions(self):
        for args in [
            ("run", "a.onnx", "--use-gpu"),
            ("run", "a.onnx", "--compute-capabilities", "8.9"),
            ("run", "a.onnx", "--load-runtime-cache", "in.bin"),
            ("run", "a.onnx", "--rtx", "--rtx"),
            ("run", "a.onnx", "--rtx", "--rtx-specialization", "wrong"),
            (
                "run",
                "a.onnx",
                "--rtx",
                "--load-runtime-cache",
                "in",
                "--save-runtime-cache",
                "in",
            ),
            (
                "run",
                "a.onnx",
                "--rtx",
                "--save-outputs",
                "out",
                "--save-runtime-cache",
                "./out",
            ),
            ("run", "a.onnx", "--rtx", "--trt", "--save-engine", "plan"),
            ("run", "a.onnx", "--rtx", "--fp16"),
            ("run", "a.onnx", "--onnx-outputs", "y", "--rtx"),
            ("run", "a.rtx", "--save-engine", "a.engine"),
            ("run", "a.rtx", "--compute-capabilities", "8.9"),
            ("run", "a.rtx", "b.rtx", "--save-runtime-cache", "cache"),
            ("inspect", "runtime", "--rtx", "--use-gpu"),
            ("inspect", "model", "--rtx", "x.onnx", "--trt"),
            ("inspect", "model", "--rtx", "x.onnx", "--save-runtime-cache", "cache"),
        ]:
            with self.subTest(args=args):
                self.check(*args)
