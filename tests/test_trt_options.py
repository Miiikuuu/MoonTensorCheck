# SPDX-License-Identifier: Apache-2.0

"""The CLI validates direct TensorRT requests before loading any optional SDK."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from cli_support import CLI


class TensorRTOptions(unittest.TestCase):
    def test_python_registration_needs_explicit_trust(self):
        for args in [
            ("convert", "m.onnx", "-o", "out.engine"),
            ("inspect", "model", "saved.engine"),
            ("inspect", "capability", "m.onnx"),
            ("run", "saved.engine"),
            ("plugin", "autotune", "m.onnx", "--plugin-dir", "patterns"),
        ]:
            with self.subTest(args=args):
                reason = self.call(*args, "--python-plugins", "register.py")
                self.assertIn("--allow-python", reason)
                self.assertNotIn("worker", reason)
        for args in [
            ["run", "saved.engine", "--allow-python"],
            ["run", "saved.engine", "--python-plugins", "a.py", "a.py", "--allow-python"],
            ["run", "saved.engine", "--python-plugins", "x.so", "--allow-python"],
            ["run", "saved.rtx", "--python-plugins", "x.py", "--allow-python"],
            ["template", "trt-config", "-o", "x.py", "--python-plugins", "x.py"],
            [
                "plugin",
                "autotune",
                "m.onnx",
                "--onnxrt",
                "--plugin-dir",
                "dir",
                "--python-plugins",
                "a.py",
                "--allow-python",
            ],
        ]:
            with self.subTest(args=args):
                reason = self.call(*args)
                self.assertNotIn("worker", reason)
                self.assertNotIn("MTC_TRT_BRIDGE", reason)

    def call(self, *args, status=2):
        with tempfile.TemporaryDirectory() as tmp:
            case = subprocess.run(
                [CLI, *args],
                cwd=tmp,
                timeout=10,
                text=True,
                capture_output=True,
                env={**os.environ, "MTC_TRT_BRIDGE": str(Path(tmp) / "missing.so")},
            )
            self.assertEqual(case.returncode, status, case.stderr + case.stdout)
            self.assertFalse(list(Path(tmp).iterdir()))
            return case.stdout if not status else case.stderr

    def test_no_native_module_needed_for_help_or_validation(self):
        self.assertIn(
            "--trt-opt-shapes", self.call("convert", "--convert-to", "trt", "--help", status=0)
        )
        self.assertIn("--trt", self.call("run", "--help", status=0))
        for command in [
            ("inspect", "runtime", "--trt"),
            ("inspect", "model", "saved.plan"),
            ("inspect", "capability", "example.onnx"),
            ("convert", "example.onnx", "-o", "out.engine"),
            ("run", "saved.engine"),
            ("run", "example.onnx", "--onnxrt", "--trt"),
        ]:
            with self.subTest(argv=command):
                self.assertIn("MTC_TRT_BRIDGE", self.call(*command))

    def test_invalid_builder_arguments_rejected_before_activation(self):
        for options in [
            ["--weight-streaming"],
            ["--preview-features", "fake"],
            ["--preview-features", "--preview-features"],
            ["--max-aux-streams", "-1"],
            ["--max-aux-streams", "2", "--max-aux-streams", "1"],
            ["--tactic-sources", "--tactic-sources"],
            ["--tactic-sources", "unsupported"],
            ["--tiling-optimization-level", "unknown"],
            ["--hardware-compatibility-level", "unknown"],
            ["--hardware-compatibility-level", "ampere_plus", "--fp8"],
            ["--hardware-compatibility-level", "ampere_plus", "--tactic-sources", "cublas"],
            ["--fp8", "--strongly-typed"],
            ["--exclude-lean-runtime"],
            ["--save-tactics", "choices.json", "--error-on-timing-cache-miss"],
            ["--save-tactics", "choices.json", "--disable-compilation-cache"],
            ["--weight-streaming", "--strongly-typed", "--fp16"],
            ["--weight-streaming-budget", "0%"],
            ["--allocation-strategy", "runtime"],
            ["--strongly-typed", "--fp16"],
            ["--layer-precisions", "add:float32"],
            ["--trt-min-shapes", "x:[2,2]", "--trt-opt-shapes", "x:[1,2]"],
            ["--trt-max-shapes", "x:[3,2]", "--trt-opt-shapes", "b:[1,2]"],
            ["--trt-max-shapes", "x:[3,2]", "--trt-opt-shapes", "x:[1]"],
            [
                "--trt-min-shapes",
                "x:[1]",
                "--trt-min-shapes",
                "x:[2]",
                "--trt-opt-shapes",
                "x:[3]",
            ],
            ["--trt-opt-shapes", "x:[]", "x:[4]"],
            ["--trt-min-shapes", "x:[N,2]"],
            ["--trt-min-shapes", "x:1,2"],
            ["--builder-optimization-level", "6"],
            ["--avg-timing-iters", "0"],
            ["--memory-pool-limit", "workspace:9999999999999999G"],
            ["--save-timing-cache", "./out.engine"],
        ]:
            with self.subTest(options=options):
                error = self.call("convert", "example.onnx", "-o", "out.engine", *options)
                self.assertNotIn("MTC_TRT_BRIDGE", error)

    def test_memory_options_are_scoped_and_validated_offline(self):
        help_text = self.call("run", "--help", status=0)
        self.assertIn("--allocation-strategy", help_text)
        self.assertIn("--weight-streaming-budget", help_text)
        for value in ["-3", "NaN", "1e100", "100.01%", "-1%", "1MB", "B", "%", "bad"]:
            with self.subTest(value=value):
                error = self.call("run", "a.plan", "--weight-streaming-budget", value)
                self.assertNotIn("MTC_TRT_BRIDGE", error)
        for cmd in [
            ["run", "a.plan", "--allocation-strategy", "auto"],
            ["run", "a.plan", "--weight-streaming"],
            ["run", "a.onnx", "--trt", "--weight-streaming-budget", "1M"],
            [
                "run",
                "a.plan",
                "--weight-streaming-budget",
                "-1",
                "--weight-streaming-budget",
                "-2",
            ],
            ["run", "a.onnx", "--allocation-strategy", "profile"],
            ["run", "a.rtx", "--allocation-strategy", "profile"],
            ["inspect", "runtime", "--trt", "--weight-streaming-budget", "1M"],
            ["inspect", "model", "a.onnx", "--trt", "--allocation-strategy", "profile"],
            ["inspect", "capability", "a.onnx", "--weight-streaming-budget", "10%"],
            ["template", "trt-config", "-o", "x.py", "--weight-streaming-budget", "100%"],
        ]:
            with self.subTest(cmd=cmd):
                self.assertNotIn("MTC_TRT_BRIDGE", self.call(*cmd))
        for value in ["-2", "-1", "0", "0B", "0%", "12.5%", "100%", "0.25m", "1e3"]:
            with self.subTest(value=value):
                error = self.call(
                    "run",
                    "a.plan",
                    "--allocation-strategy",
                    "profile",
                    "--weight-streaming-budget",
                    value,
                )
                self.assertIn("MTC_TRT_BRIDGE", error)

    def test_run_options_must_have_an_applicable_backend(self):
        for options in [
            ["a.onnx", "--fp16"],
            ["a.engine", "--fp16"],
            ["a.engine", "--provider", "cuda"],
            ["a.engine", "--threads", "1"],
            ["a.engine", "--save-engine", "out.engine"],
            ["a.onnx", "b.onnx", "--trt", "--save-engine", "out.engine"],
            [
                "a.onnx",
                "--trt",
                "--save-engine",
                "out.engine",
                "--save-outputs",
                "./out.engine",
            ],
            ["a.onnx", "--trt", "--onnxrt", "--name", "only-one"],
            ["a.engine", "--optimization-profile", "-1"],
        ]:
            with self.subTest(options=options):
                self.assertNotIn("MTC_TRT_BRIDGE", self.call("run", *options))


if __name__ == "__main__":
    unittest.main()
