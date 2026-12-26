# SPDX-License-Identifier: Apache-2.0

"""Value validation and accuracy share each runner sample."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import AccuracyResults, Comparator
from polygraphy.logger import G_LOGGER
from test_runs import oracle_inputs
from test_saved_runners import column, poly_column, save

from cli_support import invoke, invoke_polygraphy


class JointEvaluation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(temp.name)
        self.path = self.work / "runs.json"

    def checked(self, *args):
        output = invoke(*args, "--json")
        self.assertEqual(output.stderr, "")
        result = json.loads(output.stdout, parse_constant=self.fail)
        self.assertEqual(output.returncode, int(not result["passed"]))
        return result

    def test_each_verdict_can_fail_independently(self):
        options = ["--pair", "0", "1", "--compare", "distance_metrics", "--check-average"]
        for last, extra in [(2, 2), (3, 2), (2, np.inf), (3, np.nan)]:
            with self.subTest(last=last, extra=extra):
                rows = [
                    column("a", [2, 2]),
                    column("b", [2, last]),
                    column("c", [2, extra]),
                ]
                runs = oracle_inputs({"runners": rows})
                save(self.path, *rows)
                args = ["--runs", self.path]
                report = self.checked(*args, "--validate", *options)
                self.assertEqual(report["accuracy"], self.checked(*args, *options))
                self.assertEqual(
                    report["validation"], self.checked(*args, "--validate", "--check-inf")
                )
                self.assertEqual(len(report["validation"]["checks"]), 6)
                expected = Comparator.validate(runs, check_nan=True, check_inf=True)
                self.assertEqual(report["validation"]["passed"], bool(expected))
                self.assertEqual(report["accuracy"]["passed"], last == 2)
                self.assertEqual(report["passed"], bool(expected) and last == 2)
                self.assertFalse(report["stopped_early"])
                self.assertEqual(
                    report,
                    self.checked("run", "--load-outputs", self.path, *options, "--validate"),
                )

    def test_upstream_cli_and_saved_accuracy(self):
        options = ["--compare", "simple", "l2", "--validate"]
        for x in (2, 3, np.inf, np.nan):
            with self.subTest(x=x):
                first = poly_column(self.work / "a.json", "cpu", [2, 2])
                second = poly_column(self.work / "b.json", "gpu", [2, x])
                args = ["run", "--load-outputs", first, second, *options]
                oracle = invoke_polygraphy(*args)
                self.assertEqual(oracle.returncode, int(x != 2), oracle.stderr + oracle.stdout)
                scores = self.work / f"{x}.json"
                report = self.checked(*args, "--save-accuracy-results", scores)
                self.assertEqual(report["passed"], oracle.returncode == 0)
                self.assertEqual(report["validation"]["passed"], np.isfinite(x))
                upstream = AccuracyResults.load(str(scores))
                self.assertEqual(len(upstream), 2)
                self.assertEqual(bool(upstream), report["accuracy"]["passed"])

    def test_validation_cannot_be_bypassed_by_a_permissive_comparison(self):
        save(self.path, column("a", [np.inf]), column("b", [np.inf]))
        args = ["--runs", self.path, "--validate", "--compare", "simple", "--equal-inf"]
        result = self.checked(*args)
        self.assertTrue(result["accuracy"]["passed"])
        self.assertFalse(result["passed"])
        self.assertTrue(self.checked("--runs", self.path, "--validate")["passed"])
        text = invoke(*args)
        self.assertEqual(text.returncode, 1)
        self.assertIn("criterion=simple", text.stdout)
        self.assertIn("runner 1", text.stdout)
        self.assertEqual(text.stdout.splitlines()[-1], "FAIL")
        ranked = self.checked(*args, "--postprocess", "top-1")
        self.assertTrue(ranked["passed"])
        for row in ranked["validation"]["checks"]:
            self.assertEqual(row["report"]["checks"][0]["count"], 1)

    def test_stop_before_later_files_and_do_not_save_incomplete_scores(self):
        parts = self.work / "data"
        parts.mkdir()
        save(
            parts / "0.json", column("a", [1, 2]), column("b", [1, 2]), column("c", [1, np.nan])
        )
        (parts / "1.json").write_text("unread", encoding="utf8")
        options = ["--validate", "--compare", "simple", "l2", "--pair", "0", "1", "--fail-fast"]
        for source in (["--runs", parts], ["run", "--load-outputs", parts]):
            result = self.checked(*source, *options)
            self.assertTrue(result["stopped_early"])
            self.assertFalse(result["passed"])
            self.assertTrue(result["accuracy"]["passed"])
            self.assertEqual(result["validation"]["checks"][-1]["iteration"], 1)
            self.assertEqual(result["accuracy"]["comparisons"][1]["pairs"][0]["total"], 2)
            output = invoke(*source, *options, "--save-accuracy-results", self.path)
            self.assertEqual(output.returncode, 2)
            self.assertFalse(self.path.exists())
