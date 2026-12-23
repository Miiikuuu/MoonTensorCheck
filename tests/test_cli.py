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

    def test_scalar_decisions_are_separate_from_diagnostics(self):
        base = EXAMPLES / "statistics"
        args = [
            base / "reference.json",
            base / "actual.json",
            "--atol",
            "0.5",
            "--rtol",
            "0.02",
            "--atol-for",
            "spike",
            "1",
        ]
        plain = invoke(*args, "--json")
        explicit = invoke(*args, "--check-error-stat", "elemwise", "--json")
        self.assertEqual(plain.stdout, explicit.stdout)
        self.assertEqual(plain.returncode, 1)
        self.assertNotIn("decision", plain.stdout)
        for mode, value in [("max", 4), ("mean", 1), ("median", 0), ("quantile", 1)]:
            options = ["--check-error-stat", mode]
            if mode == "quantile":
                options.extend(["--error-quantile", "0.75"])
            report = self.report(*args, *options, code=1)
            spike, mixed = report["checks"]
            self.assertEqual(spike["stats"]["decision"]["abs_diff"], value)
            self.assertEqual(spike["stats"]["mismatches"], 1)
            self.assertEqual(mixed["stats"]["mismatches"], 0)
            self.assertEqual(mixed["status"], "mismatch")
            self.assertEqual(report["first_failure"], "spike" if mode == "max" else "mixed")
            text = invoke(*args, *options)
            self.assertIn("decision=" + mode, text.stdout)
            self.assertIn("Elementwise diagnostics", text.stdout)

    def test_bad_statistic_options(self):
        path = EXAMPLES / "statistics/reference.json"
        for options in [
            ["--check-error-stat"],
            ["--check-error-stat", "unknown"],
            ["--check-error-stat", "mean", "--error-quantile", "0.95"],
            ["--check-error-stat", "quantile", "--error-quantile", "-1"],
            ["--check-error-stat", "quantile", "--error-quantile", "1.001"],
            ["--check-error-stat", "quantile", "--error-quantile", "NaN"],
            ["--check-error-stat", "max", "--check-error-stat", "max"],
        ]:
            with self.subTest(options=options):
                result = invoke(path, path, *options)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
        self.assertEqual(invoke("--validate", path, "--check-error-stat", "mean").returncode, 2)

    def test_named_statistics(self):
        base = EXAMPLES / "statistics"
        args = [
            base / "reference.json",
            base / "actual.json",
            "--atol",
            "0.5",
            "--rtol",
            "0.02",
            "--atol-for",
            "spike",
            "1",
        ]
        report = self.report(
            "--error-quantile-for",
            "spike",
            "0.75",
            *args,
            "--check-error-stat-for",
            "spike",
            "quantile",
            code=0,
        )
        spike, mixed = report["checks"]
        self.assertEqual(spike["stats"]["decision"]["error_quantile"], 0.75)
        self.assertEqual(spike["stats"]["mismatches"], 1)
        self.assertNotIn("decision", mixed["stats"])
        # Explicitly opting out of the global quantile must also drop its q.
        again = self.report(
            *args,
            "--check-error-stat",
            "quantile",
            "--error-quantile",
            "0.75",
            "--check-error-stat-for",
            "mixed",
            "elemwise",
            code=0,
        )
        self.assertEqual(report, again)

    def test_bad_named_statistics(self):
        path = EXAMPLES / "statistics/reference.json"
        mode, q = "--check-error-stat-for", "--error-quantile-for"
        for options in [
            [mode, "mixed"],
            [q, "spike"],
            [mode, "mixed", "bad"],
            [mode, "Mixed", "max"],
            ["--check-error-stat", "quantile", q, "unknown", "0.75"],
            [q, "mixed", "0.5"],
            ["--check-error-stat", "quantile", q, "mixed", "0.5", mode, "mixed", "max"],
            [mode, "mixed", "mean", mode, "mixed", "median"],
            [mode, "mixed", "quantile", q, "mixed", "0", q, "mixed", "1"],
            *[[mode, "spike", "quantile", q, "spike", n] for n in ["-1", "1.1", "NaN", "inf"]],
        ]:
            with self.subTest(options=options):
                result = invoke(path, path, *options)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("error:", result.stderr)
        for options in [[mode, "mixed", "max"], [q, "spike", "0"]]:
            self.assertEqual(invoke("--validate", path, *options).returncode, 2)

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
