# SPDX-License-Identifier: Apache-2.0

"""Verify CLI contracts using only the Python standard library."""

import json
import tempfile
import unittest
from pathlib import Path

from cli_support import EXAMPLES, ROOT, invoke


class TensorCLI(unittest.TestCase):
    def report(self, *args, code):
        result = invoke(*args, "--json")
        self.assertEqual(result.returncode, code, result.stderr)
        self.assertEqual(result.stderr, "")
        report = json.loads(result.stdout, parse_constant=self.fail)
        self.assertIs(report["passed"], code == 0)
        return report

    def test_matmul(self):
        base = EXAMPLES / "matmul"
        ref, actual = base / "reference.json", base / "actual.json"
        report = self.report(ref, actual, "--atol", "0.001", "--rtol", "0", code=1)
        stats = report["checks"][0]["stats"]
        self.assertEqual(stats["mismatches"], 1)
        self.assertEqual(stats["max_abs_index"], [1, 2])
        self.assertAlmostEqual(stats["max_abs_diff"], 0.004)
        text = invoke(ref, actual, "--atol", "0.001", "--rtol", "0")
        self.assertEqual(text.returncode, 1)
        self.assertIn("[1,2] reference=1 actual=1.004", text.stdout)

    def test_layers(self):
        base = EXAMPLES / "layers"
        report = self.report(
            base / "fp32.json", base / "fp16.json", "--atol", "0.001", "--rtol", "0", code=1
        )
        self.assertEqual(report["first_failure"], "conv")
        stats = report["checks"][1]["stats"]
        self.assertEqual(stats["mismatch_ratio"], 0.25)
        self.assertEqual(stats["max_abs_index"], [0, 0])

    def test_regression(self):
        base = EXAMPLES / "regression"
        ref = base / "reference.json"
        passed = self.report(ref, base / "pass.json", code=0)
        self.assertNotIn("first_failure", passed)
        self.assertEqual(passed["atol"], 1e-5)
        self.assertEqual(passed["rtol"], 1e-5)
        self.assertEqual(
            [check["name"] for check in passed["checks"]], ["features", "scores", "label"]
        )
        report = self.report(ref, base / "fail.json", code=1)
        self.assertEqual(
            [c["status"] for c in report["checks"]],
            ["shape_mismatch", "mismatch", "missing", "unexpected"],
        )
        self.assertEqual(report["first_failure"], "features")

    def test_nonfinite_and_empty_output(self):
        document = {
            "tensors": [
                {"name": "empty", "shape": [0], "dtype": "float32", "data": []},
                {"name": "值", "shape": [], "dtype": "float64", "data": ["-Inf"]},
            ]
        }
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "baseline with spaces.json"
            path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf8")
            report = self.report(path, path, code=1)
            self.assertEqual(report["first_failure"], "值")
            empty, infinite = [item["stats"] for item in report["checks"]]
            self.assertNotIn("max_abs_index", empty)
            self.assertEqual(empty["mismatch_ratio"], 0)
            self.assertEqual(infinite["samples"][0]["abs_diff"], "NaN")
            self.report(path, path, "--equal-inf", code=0)

    def test_validation_and_override_contract(self):
        source = EXAMPLES / "validation/outputs.json"
        report = self.report("--validate", source, code=1)
        self.assertEqual(report["first_failure"], "loss")
        self.assertEqual(report["checks"][0]["inf_count"], 1)
        self.assertEqual(report["checks"][1]["samples"], [{"index": [], "value": "NaN"}])
        self.assertIn(
            'FAIL first_failure="scores"', invoke("--validate", source, "--check-inf").stdout
        )
        base = EXAMPLES / "layers"
        ref, actual = base / "fp32.json", base / "fp16.json"
        plain = self.report(ref, actual, code=1)
        self.assertTrue(all("atol" not in c and "rtol" not in c for c in plain["checks"]))
        result = invoke(
            ref,
            actual,
            "--atol",
            "0.001",
            "--rtol",
            "0",
            "--atol-for",
            "conv",
            "0.006",
            "--rtol-for",
            "pool",
            "0.0002",
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("atol=0.006 rtol=0", result.stdout)

    def test_validation_and_override_errors(self):
        path = EXAMPLES / "matmul/reference.json"
        for args in [
            ["--validate"],
            ["--validate", path, path],
            ["--validate", path, "--equal-inf"],
            ["--validate", path, "--atol", "0"],
            [path, path, "--check-inf"],
            [path, path, "--no-check-nan"],
            [path, path, "--atol-for", "product"],
            [path, path, "--atol-for", "Product", "1"],
            [path, path, "--rtol-for", "product", "-1"],
            [path, path, "--atol-for", "product", "0", "--atol-for", "product", "1"],
        ]:
            with self.subTest(args=args):
                result = invoke(*args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("error:", result.stderr)

    def test_invalid_cli_and_input(self):
        path = EXAMPLES / "matmul/reference.json"
        for args in [
            [],
            [path],
            [path, path, "--unknown"],
            [path, path, "--rtol"],
            [path, path, "--rtol", "NaN"],
            [path, path, "--atol", "-1"],
            [path, path, "--atol", "1e999"],
            [path, path, "--atol", "bad"],
            [path, ROOT / "README.md"],
            [path, ROOT / "no-such-file.json"],
        ]:
            with self.subTest(args=args):
                result = invoke(*args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("error:", result.stderr)
        self.assertEqual(invoke("--help").returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
