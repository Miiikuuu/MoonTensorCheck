# SPDX-License-Identifier: Apache-2.0

"""Compare saved scores and updated verdicts with Polygraphy 0.53.6."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import (
    AccuracyResults,
    Comparator,
    CosineSimilarityCompareFunc,
    CosineSimilarityThreshold,
    L2CompareFunc,
    L2Threshold,
    PsnrCompareFunc,
    PsnrThreshold,
    RunResults,
    SimpleCompareFunc,
    SimpleThreshold,
    SnrCompareFunc,
    SnrThreshold,
)
from polygraphy.json import save_json
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke

RUN = EXAMPLES / "runs/three.json"


class SavedComparisons(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(temp.name)
        self.path = self.work / "accuracy.json"
        self.native = self.work / "native.json"

    def checked(self, *args):
        response = invoke(*args, "--json")
        self.assertIn(response.returncode, [0, 1], response.stderr)
        self.assertEqual(response.stderr, "")
        doc = json.loads(response.stdout, parse_constant=self.fail)
        self.assertEqual(response.returncode, int(not doc["passed"]))
        return doc

    def save(self, *args):
        report = self.checked("--runs", RUN, *args, "--save-accuracy-results", self.path)
        self.native.write_text(json.dumps(report), encoding="utf8")
        return report

    def assert_parity(self, report, expected):
        self.assertEqual(report["passed"], bool(expected))
        self.assertEqual(report["aggregation"], expected.aggregation)
        self.assertEqual(len(report["pairs"]), len(expected.keys()))
        for pair in report["pairs"]:
            key = (pair["reference"], pair["actual"])
            self.assertEqual(
                (pair["matched"], pair["mismatched"], pair["total"]), expected.stats(key)
            )
            for actual, scores in zip(pair["iterations"], expected[key], strict=True):
                self.assertEqual([v["name"] for v in actual["checks"]], list(scores.keys()))
                self.assertEqual(
                    [v["status"] == "pass" for v in actual["checks"]],
                    list(map(bool, scores.values())),
                )

    def test_export_import_and_real_upstream_cli(self):
        result = self.save("--pair", "0", "1", "--metric", "l2", "--threshold", "0.1")
        self.assertFalse(result["passed"])
        (loaded,) = AccuracyResults.load(str(self.path))
        self.assert_parity(result, loaded)
        loaded.reevaluate(
            {"": L2Threshold(0), "scores": L2Threshold(0.1)}, aggregation="average"
        )
        changed = self.work / "changed.json"
        for path in (self.native, self.path):
            args = [
                "check",
                "accuracy",
                path,
                "--metric",
                "l2",
                "--threshold",
                "0",
                "--threshold-for",
                "scores",
                "0.1",
                "--check-average",
            ]
            if path == self.path:
                args += ["--save-accuracy-results", changed]
            result = self.checked(*args)
            self.assertTrue(result["passed"])
            self.assert_parity(result, loaded)
        self.assertFalse(self.checked("check", "accuracy", changed, "--per-sample")["passed"])
        (updated,) = AccuracyResults.load(str(changed))
        self.assertTrue(bool(updated))
        checked = subprocess.run(
            [
                sys.executable,
                "-c",
                "from polygraphy.tools import main; main()",
                "check",
                "accuracy",
                self.path,
                "--compare",
                "l2",
                "--l2-threshold",
                "0.1",
                "--check-average",
            ],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(checked.returncode, 0, checked.stderr + checked.stdout)

    def test_multi_metric_selection_and_threshold_directions(self):
        runs = RunResults()
        for name, values in (("cpu", [1, 1]), ("gpu", [1, 2])):
            runs.add([{"x": np.array([1.0, v])} for v in values], runner_name=name)
        funcs = [
            L2CompareFunc(),
            CosineSimilarityCompareFunc(),
            PsnrCompareFunc(),
            SnrCompareFunc(),
            SimpleCompareFunc(check_error_stat="quantile", error_quantile=0.75),
        ]
        results = Comparator.compare_accuracy(runs, compare_func=funcs)
        results.save(str(self.path))
        for mode, bound, threshold in [
            ("l2", 0.5, L2Threshold),
            ("cosine", 0.96, CosineSimilarityThreshold),
            ("psnr", 20, PsnrThreshold),
            ("snr", 10, SnrThreshold),
        ]:
            for avg in (False, True):
                with self.subTest(mode=mode, average=avg):
                    expected = AccuracyResults.load(str(self.path))
                    expected.reevaluate(
                        threshold(bound), aggregation="average" if avg else "per_sample"
                    )
                    actual = self.checked(
                        "check",
                        "accuracy",
                        self.path,
                        "--metric",
                        mode,
                        "--threshold",
                        str(bound),
                        *(["--check-average"] if avg else []),
                    )
                    self.assert_parity(actual, expected[0])
        for mode in ("max", "mean", "median", "quantile"):
            expected = AccuracyResults.load(str(self.path))
            expected.reevaluate(SimpleThreshold(mode, 0.5, 0.1))
            actual = self.checked(
                "check",
                "accuracy",
                self.path,
                "--check-error-stat",
                mode,
                "--atol",
                "0.5",
                "--rtol",
                "0.1",
            )
            self.assert_parity(actual, expected[0])
            self.assertNotIn("stats", actual["pairs"][0]["iterations"][0]["checks"][0])

    def test_collect_statistics_for_future_thresholds(self):
        self.save("--pair", "0", "1")
        for stat in ("max", "mean", "median"):
            with self.subTest(stat=stat):
                args = ["--check-error-stat", stat, "--atol", "0.1", "--rtol", "0"]
                report = self.checked("check", "accuracy", self.path, *args)
                expected = AccuracyResults.load(str(self.path))
                expected.reevaluate(SimpleThreshold(stat, 0.1, 0))
                self.assert_parity(report, expected[0])
                raw = self.checked("--runs", RUN, "--pair", "0", "1", *args)
                for left, right in zip(
                    raw["pairs"][0]["iterations"], report["pairs"][0]["iterations"], strict=True
                ):
                    self.assertEqual(left["passed"], right["passed"])
                    for a, b in zip(left["checks"], right["checks"], strict=True):
                        d = a["stats"]["decision"]
                        self.assertEqual(
                            b["summary"]["values"][stat], [d["abs_diff"], d["rel_diff"]]
                        )
        for args in [
            (),
            ("--check-error-stat", "quantile"),
            ("--check-error-stat", "elemwise"),
        ]:
            self.assertEqual(invoke("check", "accuracy", self.path, *args).returncode, 2)

    def test_saved_statistics_across_reduction_boundaries(self):
        rng = np.random.default_rng(42)
        x, y = {}, {}
        for n in (1, 127, 128, 129, 8191, 8192, 8193, 16385, 65536, 65537):
            x[str(n)] = rng.uniform(0.25, 1.75, size=n)
            y[str(n)] = x[str(n)] + rng.normal(0, 0.125, size=n)
        runs = RunResults()
        runs.add([x], runner_name="x")
        runs.add([y], runner_name="y")
        runs.save(str(self.native))
        self.checked(
            "--runs",
            self.native,
            "--check-error-stat",
            "quantile",
            "--error-quantile",
            "0.95",
            "--save-accuracy-results",
            self.path,
        )
        (loaded,) = AccuracyResults.load(str(self.path))
        (expected,) = Comparator.compare_accuracy(
            runs,
            comparisons=[(1, 0)],
            compare_func=SimpleCompareFunc(check_error_stat="quantile", error_quantile=0.95),
        )
        for mode in ("max", "mean", "median", "quantile"):
            flags = ["--check-error-stat", mode]
            if mode == "quantile":
                flags.extend(["--error-quantile", "0.95"])
            single = self.checked("--runs", self.native, *flags)
            for check in single["pairs"][0]["iterations"][0]["checks"]:
                name = check["name"]
                stored = loaded[("x", "y")][0][name]
                oracle = expected[("y", "x")][0][name]
                for channel in ("abs", "rel"):
                    key = f"{mode}_{channel}diff"
                    value = getattr(stored, key)
                    self.assertEqual(value, check["stats"]["decision"][f"{channel}_diff"])
                    self.assertAlmostEqual(value, getattr(oracle, key), places=12)

    def test_nonfinite_values_and_escaped_names(self):
        source = self.work / "nonfinite.json"
        runs = RunResults()
        name = 'quoted" key :Infinity, :NaN, : -Infinity, 测试'
        for runner in ("a", "b"):
            runs.add([{name: np.array([1.0]), "bad": np.array([np.nan])}], runner_name=runner)
        runs.save(str(source))
        first = self.checked(
            "--runs", source, "--metric", "psnr", "--save-accuracy-results", self.path
        )
        self.assertFalse(first["passed"])
        (mapped,) = AccuracyResults.load(str(self.path))
        self.assert_parity(first, mapped)
        original = Comparator.compare_accuracy(runs, compare_func=PsnrCompareFunc())
        save_json(original[0], str(self.native))
        for path in [self.path, self.native]:
            actual = self.checked(
                "check", "accuracy", path, "--metric", "psnr", "--threshold", "40"
            )
            self.assert_parity(actual, original[0])
            checks = actual["pairs"][0]["iterations"][0]["checks"]
            self.assertEqual([c["metric"]["value"] for c in checks], ["Infinity", "NaN"])
            self.assertEqual(checks[0]["name"], name)

    def test_reject_unusable_results_and_overwrite(self):
        self.save("--metric", "l2")
        original = self.path.read_bytes()
        for args in [
            ("--metric", "snr"),
            ("--threshold", "-1"),
            ("--threshold-for", "missing", "0.1"),
            ("--check-error-stat", "max"),
            ("--atol", "1"),
            ("--equal-inf",),
            ("--fail-fast",),
            ("--pair", "0", "1"),
            ("--top-k", "2"),
            ("--check-average", "--per-sample"),
            ("--save-accuracy-results", self.path),
        ]:
            with self.subTest(args=args):
                self.assertEqual(invoke("check", "accuracy", self.path, *args).returncode, 2)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(
            invoke(
                "--runs", RUN, "--validate", "--save-accuracy-results", self.path
            ).returncode,
            2,
        )
        short = self.checked("--runs", RUN, "--fail-fast")
        self.assertTrue(short["stopped_early"])
        self.native.write_text(json.dumps(short), encoding="utf8")
        self.assertEqual(
            invoke("check", "accuracy", self.native, "--check-error-stat", "max").returncode, 2
        )
        for content in [
            "{}",
            '{"lst":[],"polygraphy_class":"AccuracyResults"}',
            '{"lst":[],"lst":[]}',
            original.decode().replace("L2Result", "UnknownResult"),
            original.decode().replace("L2Threshold", "PsnrThreshold"),
            original.decode().replace('"l2_norm":0', '"l2_norm":1e999', 1),
        ]:
            self.native.write_text(content, encoding="utf8")
            self.assertEqual(invoke("check", "accuracy", self.native).returncode, 2)

    def test_verdict_only_and_displaced_runner_ids(self):
        self.save("--indices")
        self.assertEqual(invoke("check", "accuracy", self.path).returncode, 2)
        self.assertEqual(invoke("check", "accuracy", self.native).returncode, 2)
        self.path.unlink()
        self.save("--pair", "2", "0", "--metric", "l2")
        for path, index in [(self.native, 2), (self.path, 0)]:
            pair = self.checked("check", "accuracy", path, "--threshold", "1")["pairs"][0]
            self.assertEqual(pair["reference_index"], index)
            self.assertEqual(pair["reference"], "int8")


if __name__ == "__main__":
    unittest.main()
