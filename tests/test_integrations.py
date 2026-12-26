# SPDX-License-Identifier: Apache-2.0
"""Run the downstream adapter with the real CLI, without model dependencies."""

import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cli_support import CLI, EXAMPLES

HERE = EXAMPLES / "integrations/python"
compare = runpy.run_path(str(HERE / "gate.py"))["compare"]


class IntegrationGate(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "results with spaces"

    def test_replay_without_site_packages_and_reject_changed_reports(self):
        scores = np.arange(90, dtype=np.float32).reshape(30, 3)
        labels = np.arange(30, dtype=np.int64)
        expected = {"labels": labels, "probabilities": scores}
        folder = self.root / "sklearn-onnx"
        for mode in ("baseline", "control"):
            changed = scores.copy(order="F")
            if mode == "control":
                changed[2, 1] += 1
            report = compare(
                CLI,
                folder / mode,
                expected,
                {**expected, "probabilities": changed},
                atol=1e-6,
                exact=("labels",),
            )
            self.assertEqual(report["passed"], mode == "baseline")
        stats = report["checks"][1]["stats"]
        self.assertEqual(stats["mismatches"], 1)
        self.assertEqual(stats["max_abs_index"], [2, 1])
        args = [
            sys.executable,
            "-S",
            HERE / "replay.py",
            self.root,
            "--case",
            "sklearn-onnx",
            "--mtc",
            CLI,
        ]
        subprocess.run(args, check=True, capture_output=True, timeout=30)
        saved = folder / "control/report.json"
        data = json.loads(saved.read_bytes())
        data["checks"][1]["stats"]["mismatches"] = 0
        saved.write_text(json.dumps(data), encoding="utf8")
        result = subprocess.run(args, capture_output=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"CLI report changed", result.stderr)

    def test_exact_label_and_existing_output(self):
        expected = {"labels": np.array([1]), "scores": np.array([0.5])}
        actual = {"labels": np.array([2]), "scores": np.array([0.6])}
        report = compare(CLI, self.root, expected, actual, atol=1, exact=("labels",))
        self.assertEqual(report["first_failure"], "labels")
        self.assertEqual([c["status"] for c in report["checks"]], ["mismatch", "pass"])
        with self.assertRaises(FileExistsError):
            compare(CLI, self.root, expected, expected, atol=1)
        self.assertEqual(json.loads((self.root / "report.json").read_bytes()), report)

    def test_input_error_is_not_a_numerical_regression(self):
        values = {"x": np.array([1.0])}
        with self.assertRaises(subprocess.CalledProcessError) as error:
            compare(CLI, self.root, values, values, atol=-1)
        self.assertEqual(error.exception.returncode, 2)
        self.assertIn(b"error:", error.exception.stderr)
        self.assertFalse((self.root / "report.json").exists())
