# SPDX-License-Identifier: Apache-2.0
"""Verify structured comparison scripts against the installed Polygraphy CLI."""

import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from polygraphy.comparator import AccuracyResults, RunResults
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke, invoke_polygraphy

RUNS = EXAMPLES / "runs/three.json"
COMPARE = "--compare-func-script"
MNIST = EXAMPLES / "ascend/mnist_outputs.py"


class ScriptScores(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "metric.py"
        self.scores = self.root / "scores.json"
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.enterContext(patch.dict(os.environ, MTC_PYTHON=sys.executable))

    def report(self, *args, code=0):
        result = invoke(*args, "--json")
        self.assertEqual(result.returncode, code, result.stderr + result.stdout[:400])
        self.assertEqual(result.stderr, "")
        data = json.loads(result.stdout, parse_constant=self.fail)
        self.assertEqual(data["passed"], code == 0)
        return data

    def parity(self, runs, *args, code=0):
        if "--check-average" in args:
            self.scores = self.root / "averages.json"
        path = self.root / "runs.json"
        runs.save(str(path))
        flags = ["run", "--load-outputs", path, *args, "--save-accuracy-results"]
        oracle = self.root / "oracle.json"
        result = invoke_polygraphy(*flags, oracle)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout[-1200:])
        report = self.report(*flags, self.scores, code=code)
        (expected,) = AccuracyResults.load(str(oracle))
        (actual,) = AccuracyResults.load(str(self.scores))
        self.assertEqual(actual.aggregation, expected.aggregation)
        self.assertEqual(bool(actual), bool(expected))
        self.assertEqual(bool(expected), report["passed"])
        for key in expected.keys():
            self.assertEqual(actual.stats(key), expected.stats(key))
            for row, other in zip(actual[key], expected[key], strict=True):
                self.assertEqual(list(row), list(other))
                for name, value in row.items():
                    target = other[name]
                    self.assertIs(type(value), type(target))
                    self.assertEqual(bool(value), bool(target))
                    if not isinstance(value, bool):
                        self.assertEqual(value.metric_values(), target.metric_values())
                        self.assertEqual(vars(value.thresholds), vars(target.thresholds))
        return report

    def test_ascend_confidence_average_and_offline_threshold_change(self):
        records = json.loads((EXAMPLES / "ascend/mnist-a3-9382.json").read_bytes())
        runs = RunResults()
        for runner in (records["runners"][0], records["runners"][3]):
            rows = []
            for sample in runner["iterations"]:
                (t,) = sample["outputs"]["tensors"]
                rows.append({t["name"]: np.array(t["data"], t["dtype"]).reshape(t["shape"])})
            runs.add(rows, runner_name=runner["name"])
        result = self.parity(
            runs,
            "--postprocess-func-script",
            MNIST,
            COMPARE,
            f"{MNIST}:DigitDrift",
            "--check-average",
        )
        (pair,) = result["pairs"]
        self.assertEqual(pair["matched"], 11)
        self.assertEqual(pair["averages"][0]["metric"]["value"], 0)
        drift = pair["averages"][1]["metric"]["value"]
        self.assertAlmostEqual(drift, 0.00015674191852820365)
        native = self.root / "report.json"
        native.write_text(json.dumps(result), encoding="utf8")
        # No raw inputs and no worker are needed to tighten the tolerances.
        with patch.dict(os.environ, MTC_PYTHON="no-python-available"):
            for path in (native, self.scores):
                base = ("check", "accuracy", path, "--metric", "l2", "--threshold", "0")
                failed = self.report(*base, "--per-sample", code=1)
                self.assertEqual(failed["first_failure"], "confidence")
                self.report(*base, "--threshold-for", "confidence", "0.002")

    def test_simple_metrics_fail_one_sample_and_pass_on_average(self):
        self.script.write_text(
            textwrap.dedent("""
            from polygraphy.comparator import OutputCompareResult, SimpleThreshold

            class Compare:
                def thresholds_for(self, name):
                    return SimpleThreshold("mean", 0.25, 0.0)

                def __call__(self, a, b):
                    v = float(abs(a["x"] - b["x"])[0])
                    return {"delta": OutputCompareResult(
                        v, v, v, v, v, v, None, None, self.thresholds_for("delta")
                    )}
        """),
            encoding="utf8",
        )
        runs = self.two_samples()
        args = (COMPARE, f"{self.script}:Compare")
        per_sample = self.parity(runs, *args, code=1)
        self.assertEqual(per_sample["first_iteration"], 1)
        result = self.parity(runs, *args, "--check-average")
        (pair,) = result["pairs"]
        self.assertEqual(pair["matched"], 1)
        self.assertEqual(pair["averages"][0]["decision"]["abs_diff"], 0.25)
        self.report(
            "check",
            "accuracy",
            self.scores,
            "--check-error-stat",
            "max",
            "--atol",
            "0.05",
            code=1,
        )

    @staticmethod
    def two_samples():
        runs = RunResults()
        for name, value in [("left", 1.0), ("right", 1.5)]:
            runs.add([{"x": np.array([n])} for n in (1.0, value)], runner_name=name)
        return runs

    def test_all_result_families_elementwise_and_bool_round_trip(self):
        self.script.write_text(
            textwrap.dedent("""
            import polygraphy.comparator as c

            def compare_outputs(a, b):
                return {
                    "l2": c.L2Result(0.5, c.L2Threshold(0.5)),
                    "cosine": c.CosineSimilarityResult(0.9, c.CosineSimilarityThreshold(0.8)),
                    "psnr": c.PsnrResult(20.0, c.PsnrThreshold(21.0)),
                    "snr": c.SnrResult(22.0, c.SnrThreshold(21.0)),
                    "lpips": c.PerceptualMetricsResult(0.03, c.LpipsThreshold(0.03)),
                    "pixel": c.OutputCompareResult(
                        1.0, 1.0, 0.1, 0.1, 0.0, 0.0, None, None,
                        c.SimpleThreshold("elemwise", 0, 0), passed=False,
                    ),
                    "rank": True,
                }
        """),
            encoding="utf8",
        )
        data = self.parity(self.two_samples(), COMPARE, self.script, code=1)
        self.assertEqual(data["first_failure"], "psnr")
        row = data["pairs"][0]["iterations"][0]["checks"]
        self.assertEqual(
            [v["status"] == "mismatch" for v in row],
            [False, False, True, False, False, True, False],
        )
        self.assertIs(row[5]["summary"]["passed"], False)
        self.assertNotIn("metric", row[6])

    def test_nonfinite_scores_and_numpy_scalars_cross_the_worker(self):
        self.script.write_text(
            textwrap.dedent("""
            import numpy as np
            import polygraphy.comparator as c

            def compare_outputs(a, b):
                return {
                    "psnr": c.PsnrResult(np.inf, c.PsnrThreshold(np.float32(30))),
                    "snr": c.SnrResult(-np.inf, c.SnrThreshold(0)),
                    "cos": c.CosineSimilarityResult(np.nan, c.CosineSimilarityThreshold(0.9)),
                    "delta": c.OutputCompareResult(
                        np.inf, np.nan, 0.0, 0.0, None, None, None, None,
                        thresholds=c.SimpleThreshold("max", 0.0, 0.0),
                    ),
                    "l2": c.L2Result(np.float32(0.5), c.L2Threshold(np.float32(0.5))),
                }
        """),
            encoding="utf8",
        )
        data = self.report(
            "--runs", RUNS, COMPARE, self.script, "--save-accuracy-results", self.scores, code=1
        )
        row = data["pairs"][0]["iterations"][0]["checks"]
        self.assertEqual(
            [v["status"] == "pass" for v in row], [True, False, False, False, True]
        )
        (loaded,) = AccuracyResults.load(str(self.scores))
        scores = loaded[("reference", "fp16")][0]
        self.assertTrue(np.isposinf(scores["psnr"].psnr))
        self.assertTrue(np.isneginf(scores["snr"].snr))
        self.assertTrue(np.isnan(scores["cos"].cosine_similarity))
        self.assertTrue(np.isnan(scores["delta"].max_reldiff))

    def test_invalid_callback_scores_never_produce_accuracy_files(self):
        for expr, message in [
            ("{'polygraphy_class': 'L2Result'}", "boolean comparison"),
            ("type('L2Result', (), {})()", "boolean comparison"),
            ("c.L2Result(0.1, c.SnrThreshold(0.5))", "invalid threshold"),
            ("c.L2Result(-1.0, c.L2Threshold(1))", "negative"),
            ("c.L2Result(0.0)", "supported Polygraphy threshold"),
            ("c.L2Result(True, c.L2Threshold(0))", "numeric"),
            ("c.PerceptualMetricsResult(None, c.LpipsThreshold(0.1))", "numeric"),
            (
                "c.OutputCompareResult(*([None] * 8), c.SimpleThreshold('mean',0,0))",
                "missing saved statistic",
            ),
            (
                "c.OutputCompareResult(*([1.] * 8), c.SimpleThreshold('elemwise',0,0))",
                "missing elementwise verdict",
            ),
            (
                "c.OutputCompareResult(*([1.] * 8), c.SimpleThreshold('mean',0,0), True)",
                "unexpected stored verdict",
            ),
        ]:
            with self.subTest(expr=expr):
                self.script.write_text(
                    "import polygraphy.comparator as c\ndef compare_outputs(a,b):\n"
                    f"    return {{'bad': {expr}}}\n",
                    encoding="utf8",
                )
                result = invoke(
                    "--runs", RUNS, COMPARE, self.script, "--save-accuracy-results", self.scores
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr)
                self.assertIn("bad", result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertFalse(self.scores.exists())

    def test_average_requires_protocol_and_consistent_measurements(self):
        for method, result, message in [
            ("", "True", "thresholds_for"),
            ("c.SimpleThreshold('elemwise', 0, 0)", "True", "elementwise"),
            ("c.L2Threshold(0.5)", "True", "consistent scalar"),
            ("c.L2Threshold(0.5)", "c.L2Result(0, c.L2Threshold(self.i))", "consistent scalar"),
        ]:
            with self.subTest(method=method, result=result):
                code = "import polygraphy.comparator as c\nclass Check:\n    i = 0\n"
                if method:
                    code += f"    def thresholds_for(self, name): return {method}\n"
                code += f"    def __call__(self, a, b):\n        self.i += 1\n        return {{'score': {result}}}\n"
                self.script.write_text(code, encoding="utf8")
                response = invoke(
                    "--runs", RUNS, COMPARE, f"{self.script}:Check", "--check-average"
                )
                self.assertEqual(response.returncode, 2, response.stderr)
                self.assertIn(message, response.stderr)


if __name__ == "__main__":
    unittest.main()
