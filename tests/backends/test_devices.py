# SPDX-License-Identifier: Apache-2.0
"""Run the device check on CPU and exercise its failure paths without accelerators."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_ascend import fake_runtime

from cli_support import EXAMPLES, invoke, invoke_polygraphy

SCRIPT = EXAMPLES / "devices/verify.py"
REFERENCE = EXAMPLES / "ascend/expected.json"


class DeviceCheck(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.capture = self.root / "device report"

    def run_example(self, *args, status=0):
        result = subprocess.run(
            [sys.executable, SCRIPT, *args], text=True, capture_output=True, timeout=60
        )
        self.assertEqual(result.returncode, status, result.stderr + result.stdout)
        return result.stdout if status == 0 else result.stderr

    def read(self, name):
        return json.loads((self.capture / name).read_text(encoding="utf8"))

    def test_real_cpu_replay_and_control_agree_with_polygraphy(self):
        self.run_example("--provider", "cpu", "--output", self.capture)
        summary = self.read("summary.json")
        self.assertEqual(summary["status"], "verified")
        self.assertEqual(summary["runtime"][0]["selected_providers"], ["CPUExecutionProvider"])
        self.assertEqual(summary["pairs"], 1)
        self.assertEqual(self.read("negative.json")["pairs"][0]["matched"], 4)
        # A fresh process can replay the evidence with no model runtime.
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "absent.so")):
            self.assertIn("Offline replay passed", self.run_example("--replay", self.capture))
        outputs = self.read("outputs.json")
        rows = outputs["runners"][0]["iterations"]
        rows[0]["outputs"]["tensors"][0]["data"][0] += 0.5
        control = self.root / "altered.json"
        control.write_text(json.dumps(outputs), encoding="utf8")
        for index, source in enumerate([REFERENCE, self.capture / "outputs.json", control]):
            pg = self.root / f"pg-{index}.json"
            converted = invoke("data", "convert", source, "--polygraphy", "-o", pg)
            self.assertEqual(converted.returncode, 0, converted.stderr)
            if index:
                result = invoke_polygraphy(
                    "run",
                    "--load-outputs",
                    self.root / "pg-0.json",
                    pg,
                    "--atol",
                    "0",
                    "--rtol",
                    "0",
                )
                self.assertEqual(result.returncode, index - 1, result.stdout + result.stderr)
        self.assertEqual(self.read("outputs.json")["runners"][0]["name"], "cpu-0")
        self.run_example("--provider", "cpu", "--output", self.capture, status=2)
        (self.capture / "outputs.json").write_text("{}", encoding="utf8")
        self.assertIn("checksum mismatch", self.run_example("--replay", self.capture, status=2))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux AscendCL test double")
    def test_two_simulated_ascend_contexts_work_without_onnx_runtime(self):
        model = self.root / "dynamic.om"
        model.write_bytes(b"test double")
        with patch.dict(
            os.environ,
            MTC_ASCENDCL_LIBRARY=str(fake_runtime(self.root)),
            MTC_FAKE_ACL_CASE="batch",
            MTC_ONNXRUNTIME_LIBRARY=str(self.root / "absent.so"),
        ):
            self.run_example(
                "--provider",
                "ascend",
                "--devices",
                "1",
                "0",
                "--om",
                model,
                "--output",
                self.capture,
            )
            error = self.run_example(
                "--provider",
                "ascend",
                "--devices",
                "2",
                "--om",
                model,
                "--output",
                self.root / "absent",
                status=2,
            )
            self.assertIn("not visible", error)
        self.assertEqual(self.read("summary.json")["runtime"][0]["soc"], "TestNPU")
        rows = self.read("outputs.json")["runners"]
        self.assertEqual([row["name"] for row in rows], ["ascend-1", "ascend-0"])
        self.assertEqual(self.read("summary.json")["pairs"], 3)
        self.assertIn("Offline replay passed", self.run_example("--replay", self.capture))

    def test_failed_registration_and_malformed_lists_never_look_like_success(self):
        for args in [
            ["--provider", "cuda", "--devices", "0", "0"],
            ["--provider", "cann", "--devices", "-1"],
            ["--provider", "ascend"],
            ["--provider", "cpu", "--devices", "1"],
        ]:
            with self.subTest(args=args):
                self.run_example(*args, "--output", self.capture, status=2)
                self.assertFalse(self.capture.exists())
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "absent.so")):
            self.run_example("--provider", "cann", "--output", self.capture, status=2)
        self.assertEqual(self.read("summary.json")["status"], "incomplete")
        self.assertFalse((self.capture / "outputs.json").exists())
        self.assertIn(
            "incomplete capture", self.run_example("--replay", self.capture, status=2)
        )
