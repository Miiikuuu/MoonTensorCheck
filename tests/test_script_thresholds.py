# SPDX-License-Identifier: Apache-2.0
"""Recheck stored metrics with the same threshold scripts as Polygraphy."""

import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from polygraphy.comparator import AccuracyResults
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke, invoke_polygraphy

SCRIPT_FLAG = "--compare-func-script"
RUNS = EXAMPLES / "runs/three.json"


class ThresholdScripts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.script = self.root / "check bounds.py"
        self.events = self.root / "calls"
        self.saved = self.root / "scores.json"
        self.enterContext(patch.dict(os.environ, MTC_PYTHON=sys.executable))
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        original = invoke(
            "--runs",
            RUNS,
            "--pair",
            "0",
            "1",
            "--compare",
            "l2",
            "cosine_similarity",
            "simple",
            "--check-error-stat",
            "mean",
            "--save-accuracy-results",
            self.saved,
        )
        self.assertEqual(original.returncode, 1, original.stderr)
        self.source = self.saved.read_bytes()

    def write(self, expr):
        self.script.write_text(
            textwrap.dedent(f"""
                from pathlib import Path
                import polygraphy.comparator as c
                import numpy as np

                def log(name):
                    with Path(__file__).with_name("calls").open("a") as f:
                        print(name, file=f)

                log("import")

                class Policy:
                    def __call__(self, *args):
                        raise AssertionError("raw comparison must never run")

                    def thresholds_for(self, name):
                        log(name)
                        return {expr}
            """),
            encoding="utf8",
        )
        return f"{self.script}:Policy"

    def parity(self, expr, average, code):
        source = self.write(expr)
        flags = ["check", "accuracy", self.saved, SCRIPT_FLAG, source]
        if average:
            flags.append("--check-average")
        oracle = self.root / "oracle.json"
        actual = self.root / "actual.json"
        upstream = invoke_polygraphy(*flags, "--save-accuracy-results", oracle)
        self.assertEqual(upstream.returncode, code, upstream.stderr + upstream.stdout[-800:])
        self.events.unlink()
        if not average:
            flags.append("--per-sample")
        proc = invoke(*flags, "--save-accuracy-results", actual, "--json")
        self.assertEqual(proc.returncode, code, proc.stderr)
        self.assertEqual(proc.stderr, "")
        self.assertEqual(self.saved.read_bytes(), self.source)
        self.assertEqual(self.events.read_text().splitlines(), ["import", "scores", "label"])
        (expected,) = AccuracyResults.load(str(oracle))
        (result,) = AccuracyResults.load(str(actual))
        self.assertEqual(expected.aggregation, result.aggregation)
        self.assertEqual(bool(expected), bool(result))
        self.assertEqual(bool(result), code == 0)
        key = ("reference", "fp16")
        self.assertEqual(expected.stats(key), result.stats(key))
        for row, reference in zip(result[key], expected[key], strict=True):
            self.assertEqual(list(row), list(reference))
            for name, score in row.items():
                other = reference[name]
                self.assertIs(type(score), type(other))
                self.assertEqual(score.metric_values(), other.metric_values())
                self.assertEqual(vars(score.thresholds), vars(other.thresholds))
                self.assertEqual(bool(score), bool(other))
        return json.loads(proc.stdout, parse_constant=self.fail)

    def test_per_output_thresholds_only_recheck_the_selected_metric(self):
        data = self.parity('c.L2Threshold(0.1 if name == "scores" else 0)', False, 1)
        self.assertEqual(data["first_iteration"], 1)
        self.assertEqual(data["first_failure"], "scores")
        self.assertEqual(data["pairs"][0]["matched"], 2)

    def test_average_and_a_later_aggregation_override(self):
        data = self.parity('c.L2Threshold(0.1 if name == "scores" else 0)', True, 0)
        self.assertAlmostEqual(data["pairs"][0]["averages"][0]["metric"]["value"], 0.25 / 3)
        path = self.root / "actual.json"
        args = ("check", "accuracy", path, SCRIPT_FLAG, f"{self.script}:Policy")
        self.assertEqual(invoke(*args).returncode, 0)
        self.assertEqual(invoke(*args, "--per-sample").returncode, 1)

    def test_saved_simple_statistics_and_output_specific_tolerances(self):
        data = self.parity(
            'c.SimpleThreshold("mean", 0.125 if name == "scores" else 0.0, 0.0)', False, 0
        )
        row = data["pairs"][0]["iterations"][1]["checks"]
        self.assertEqual([c["atol"] for c in row], [0.125, 0.0])
        self.assertEqual(row[0]["summary"]["check_error_stat"], "mean")

    def test_reject_missing_statistic_and_inconsistent_or_invalid_bounds(self):
        for i, (expr, message) in enumerate(
            [
                ('c.SimpleThreshold("quantile", 0.0, 0.0)', "no saved quantile"),
                ('c.SimpleThreshold("elemwise", 0, 0)', "scalar error statistic"),
                (
                    'c.L2Threshold(1) if name == "scores" else c.SnrThreshold(1)',
                    "mixed threshold",
                ),
                ("c.PsnrThreshold(30)", "no saved comparison matches"),
                ("c.L2Threshold(-1)", "non-negative"),
                ("c.L2Threshold(np.inf)", "finite"),
                ("c.L2Threshold(True)", "numeric"),
                ("{'polygraphy_class':'L2Threshold', 'threshold': 1}", "supported Polygraphy"),
            ]
        ):
            with self.subTest(expr=expr):
                target = self.root / f"failed-{i}.json"
                proc = invoke(
                    "check",
                    "accuracy",
                    self.saved,
                    SCRIPT_FLAG,
                    self.write(expr),
                    "--save-accuracy-results",
                    target,
                )
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn(message, proc.stderr)
                self.assertFalse(target.exists())
                self.assertEqual(self.saved.read_bytes(), self.source)
        self.script.write_text(
            "def compare_outputs(a, b): return {'ok': True}\n", encoding="utf8"
        )
        proc = invoke("check", "accuracy", self.saved, SCRIPT_FLAG, self.script)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("thresholds_for", proc.stderr)

    def test_invalid_files_and_postprocessing_do_not_import_scripts(self):
        source = self.write("c.L2Threshold(1.0)")
        for args in [
            (RUNS,),
            (self.saved, "--postprocess-func-script", source),
            (self.saved, "--validate"),
            (self.saved, "--fail-fast"),
        ]:
            result = invoke("check", "accuracy", *args, SCRIPT_FLAG, source)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertFalse(self.events.exists())


if __name__ == "__main__":
    unittest.main()
