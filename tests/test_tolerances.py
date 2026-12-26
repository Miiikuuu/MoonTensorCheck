# SPDX-License-Identifier: Apache-2.0
"""Differential checks for per-output comparison arguments."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import RunResults
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke, invoke_polygraphy


class PerOutputOptions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.root = Path(tmp.name)

    def saved(self, runner, **outputs):
        data = RunResults()
        data.add([{k: np.asarray(v) for k, v in outputs.items()}], runner_name=runner)
        path = self.root / f"{runner}.json"
        data.save(str(path))
        return path

    def check(self, *args, passed=True):
        proc = invoke(*args, "--json")
        self.assertEqual(proc.returncode, int(not passed), proc.stderr + proc.stdout[:600])
        self.assertEqual(proc.stderr, "")
        report = json.loads(proc.stdout)
        self.assertEqual(report["passed"], passed)
        return report

    def compare(self, ref, actual, options, *, passed=True, reference_second=False):
        # SimpleCompareFunc uses the second operand as the relative denominator.
        paths = (actual, ref) if reference_second else (ref, actual)
        oracle = invoke_polygraphy("run", "--load-outputs", *paths, *options)
        self.assertEqual(oracle.returncode, int(not passed), oracle.stderr + oracle.stdout)
        report = self.check("run", "--load-outputs", ref, actual, *options, passed=passed)
        self.assertEqual(
            self.check(
                "run", "--load-outputs", ref, actual, "--stream", *options, passed=passed
            ),
            report,
        )
        runs = RunResults.load(str(ref))
        for name, rows in RunResults.load(str(actual)).items():
            runs.add(rows, runner_name=name)
        together = self.root / "combined.json"
        runs.save(str(together))
        self.assertEqual(self.check("--runs", together, *options, passed=passed), report)
        return report

    def test_port_name_quantile_relative_boundary_and_saved_scores(self):
        ref = self.saved("ref", **{"scores:0": [1.0] * 4, "scale": [2.0], "id": [1.0]})
        actual = self.saved(
            "test", **{"scores:0": [1.0, 1.0, 1.0, 5.0], "scale": [2.25], "id": [1.0]}
        )
        flags = [
            "--compare",
            "simple",
            "--abs-tol",
            "0",
            "scores:0:1",
            "--rel-tol",
            "scale:0.125",
            "0",
            "--check-error-stat",
            "mean",
            "scores:0:quantile",
            "scale:max",
            "--error-quantile",
            "scores:0:0.75",
        ]
        full = self.compare(ref, actual, flags, reference_second=True)
        checks = full["comparisons"][0]["pairs"][0]["iterations"][0]["checks"]
        self.assertEqual([c["name"] for c in checks], ["scores:0", "scale", "id"])
        self.assertEqual([c["status"] for c in checks], ["pass"] * 3)
        self.assertEqual(checks[0]["stats"]["decision"]["abs_diff"], 1)
        self.assertEqual(checks[1]["stats"]["decision"]["rel_diff"], 0.125)
        for old, new in [("scores:0:1", "scores:0:0.99"), ("scale:0.125", "scale:0.124")]:
            with self.subTest(new=new):
                fail = self.compare(
                    ref,
                    actual,
                    [new if t == old else t for t in flags],
                    passed=False,
                    reference_second=True,
                )
                rows = fail["comparisons"][0]["pairs"][0]["iterations"][0]["checks"]
                self.assertEqual(
                    [c["name"] for c in rows if c["status"] != "pass"],
                    [new.rsplit(":", 1)[0]],
                )
        scores = self.root / "scores.json"
        current = self.check(
            "run", "--load-outputs", ref, actual, *flags, "--save-accuracy-results", scores
        )
        for row in current["comparisons"][0]["pairs"][0]["iterations"][0]["checks"]:
            self.assertIn("values", row.pop("summary"))
        self.assertEqual(current, full)
        replay = ["check", "accuracy", scores, "--compare", "simple"]
        self.check(*replay, "--atol", "0", "scores:0:1", "--rtol", "0", "scale:0.125")
        self.check(
            *replay, "--atol", "0", "scores:0:0.99", "--rtol", "scale:0.125", passed=False
        )

    def test_indices_metric_aliases_and_infinities(self):
        ref = self.saved("cpu", rank=[0, 1, 2], stable=[2, 1, 0])
        actual = self.saved("gpu", rank=[1, 0, 2], stable=[2, 1, 0])
        flags = ["--compare", "indices", "--index-tolerance", "0"]
        self.compare(ref, actual, flags + ["rank:1"])
        self.compare(ref, actual, flags + ["rank:0"], passed=False)
        ref = self.saved("cpu", scores=[2.0, 4.0], stable=[2.0, 3.0])
        actual = self.saved("gpu", scores=[2.0, 4.25], stable=[2.0, 3.0])
        thresholds = [
            "--compare",
            "l2",
            "quality_metrics",
            "--l2-tolerance",
            "0",
            "scores:0.25",
            "--psnr-tolerance",
            "20",
            "scores:10",
            "--snr-tolerance",
            "25",
            "scores:10",
        ]
        report = self.compare(ref, actual, thresholds)
        canonical = [t.replace("-tolerance", "-threshold") for t in thresholds]
        self.assertEqual(report, self.check("run", "--load-outputs", ref, actual, *canonical))
        self.assertEqual(len(report["comparisons"]), 3)
        ref = self.saved("cpu", x=[np.inf, -np.inf, 0.0])
        actual = self.saved("gpu", x=[np.inf, -np.inf, 0.0])
        report = self.compare(ref, actual, ["--infinities-compare-equal"])
        self.assertEqual(
            report, self.check("run", "--load-outputs", ref, actual, "--equal-inf")
        )

    def test_file_order_and_explicit_flags_are_compatible(self):
        layers = EXAMPLES / "layers"
        ref, actual = layers / "fp32.json", layers / "fp16.json"
        old = self.check(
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
        self.assertEqual(
            old,
            self.check(
                "--atol", "0.001", "conv:0.006", ref, "--rtol", "0", "pool:0.0002", actual
            ),
        )
        self.assertEqual(
            old,
            self.check(
                ref,
                actual,
                "--abs-tol",
                "conv:0.006",
                "0.001",
                "--rel-tol",
                "0",
                "--rtol-for",
                "pool",
                "0.0002",
            ),
        )
        ref = EXAMPLES / "statistics/reference.json"
        actual = EXAMPLES / "statistics/actual.json"
        self.assertEqual(
            self.check(
                ref,
                actual,
                "--metric",
                "l2",
                "--threshold",
                "0",
                "--threshold-for",
                "mixed",
                "3",
                "--threshold-for",
                "spike",
                "4",
            ),
            self.check("--threshold", "mixed:3", "0", "spike:4", ref, actual, "--metric", "l2"),
        )

    def test_invalid_groups_do_not_fall_back_to_defaults(self):
        sample = EXAMPLES / "runs/three.json"
        for options in [
            ["--abs-tol"],
            ["--atol", "0", "scores:-0.01"],
            ["--atol", "scores:0", "--atol-for", "scores", "2"],
            ["--atol", "1", "--abs-tol", "1"],
            ["--rel-tol", "label:NaN"],
            ["--rtol", "1", "scores:"],
            ["--rtol", ":1"],
            ["--abs-tol", "scores:0.1", "scores:0.2"],
            ["--atol", "NOMATCH:0.5"],
            ["--check-error-stat", "label:unknown"],
            ["--check-error-stat", "max", "scores:quantile", "--error-quantile", "label:1"],
            ["--check-error-stat", "quantile", "--error-quantile", "scores:1.01"],
            ["--compare", "indices", "--index-tolerance", "0", "scores:0.1"],
            ["--compare", "indices", "--index-tolerance", "scores:-1"],
            ["--compare", "simple", "--snr-tolerance", "2"],
            ["--compare", "l2", "--l2-tolerance", "0", "--l2-threshold", "0"],
            ["--compare", "snr", "--psnr-tolerance", "0"],
            ["--compare", "l2", "--infinities-compare-equal"],
            ["--compare", "simple", "--lpips-tolerance", "0.5"],
        ]:
            for prefix in [["--runs", sample], ["run", "--load-outputs", sample]]:
                with self.subTest(options=options, command=prefix[0]):
                    proc = invoke(*prefix, *options)
                    self.assertEqual(proc.returncode, 2, proc.stderr + proc.stdout[:300])
                    self.assertFalse(proc.stdout)
                    self.assertIn("error:", proc.stderr)
