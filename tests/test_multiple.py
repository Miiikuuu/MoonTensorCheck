# SPDX-License-Identifier: Apache-2.0

"""Ordered comparator groups, streaming, and reusable Polygraphy scores."""

import copy
import json
import shlex
import tempfile
import unittest
from pathlib import Path

from consumer_support import blocks, run_consumer
from polygraphy.comparator import (
    AccuracyResults,
    Comparator,
    CosineSimilarityCompareFunc,
    L2CompareFunc,
    PsnrCompareFunc,
    SimpleCompareFunc,
    SnrCompareFunc,
)
from polygraphy.logger import G_LOGGER
from test_runs import oracle_inputs

from cli_support import EXAMPLES, ROOT, invoke

RUN = EXAMPLES / "runs/three.json"
DISTANCE = ["--compare", "distance_metrics"]


class MultipleCriteria(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(directory.name)
        self.native = self.work / "native.json"
        self.saved = self.work / "scores.json"
        self.source = json.loads(RUN.read_text())

    def checked(self, *args):
        result = invoke(*args, "--json")
        self.assertEqual(result.stderr, "")
        doc = json.loads(result.stdout, parse_constant=self.fail)
        self.assertEqual(result.returncode, int(not doc["passed"]))
        return doc

    def rejected(self, *args):
        result = invoke(*args)
        self.assertEqual(result.returncode, 2, result.stdout[:200])
        self.assertIn("error:", result.stderr)
        self.assertFalse(result.stdout)

    def assert_group(self, group, expected):
        self.assertEqual(group["passed"], bool(expected))
        for report, oracle in zip(group["comparisons"], expected, strict=True):
            self.assertEqual(report["passed"], bool(oracle))
            self.assertEqual(report["aggregation"], oracle.aggregation)
            for pair, (key, samples) in zip(report["pairs"], oracle.items(), strict=True):
                self.assertEqual((pair["reference"], pair["actual"]), key)
                counts = tuple(pair[k] for k in ("matched", "mismatched", "total"))
                self.assertEqual(counts, oracle.stats(key))
                for iteration, row in zip(pair["iterations"], samples, strict=True):
                    self.assertEqual([c["name"] for c in iteration["checks"]], list(row))
                    for check, score in zip(iteration["checks"], row.values(), strict=True):
                        self.assertEqual(check["status"] == "pass", bool(score))
                        if "metric" in check:
                            metric = check["metric"]
                            field = {"l2": "l2_norm", "cosine": "cosine_similarity"}.get(
                                metric["metric"], metric["metric"]
                            )
                            self.assertAlmostEqual(
                                float(metric["value"]), getattr(score, field)
                            )

    def test_aliases_shared_input_and_polygraphy_scores(self):
        # The absolute tolerance drives simple here. The independent simple
        # parity tests cover the different relative-denominator convention.
        funcs = [
            CosineSimilarityCompareFunc(0.99999),
            L2CompareFunc({"": 0, "scores": 0.1}),
            SimpleCompareFunc(check_error_stat="max", atol=0.1, rtol=0),
            PsnrCompareFunc(-2.5),
            SnrCompareFunc(20),
        ]
        flags = [
            "--compare-func",
            "cosine_similarity",
            "distance_metrics",
            "simple",
            "quality_metrics",
            "snr",
            "--compare",
            "l2",
            "--check-error-stat",
            "max",
            "--atol",
            "0.1",
            "--rtol",
            "0",
            "--l2-threshold",
            "0",
            "scores:0.1",
            "--cosine-similarity-threshold",
            "0.99999",
            "--psnr-threshold",
            "-2.5",
            "--snr-threshold",
            "20",
        ]
        for average in (False, True):
            with self.subTest(average=average):
                expected = Comparator.compare_accuracy(
                    oracle_inputs(self.source),
                    compare_func=funcs,
                    check_average=average,
                )
                saved = self.work / f"{average}.json"
                group = self.checked(
                    "--runs",
                    RUN,
                    *flags,
                    *(["--check-average"] if average else []),
                    "--save-accuracy-results",
                    saved,
                )
                self.assertEqual(
                    group["criteria"], ["cosine_similarity", "l2", "simple", "psnr", "snr"]
                )
                self.assertFalse(group["stopped_early"])
                self.assert_group(group, expected)
                self.assert_group(group, AccuracyResults.load(str(saved)))
                # Old one-criterion calls keep their report schema.
                l2 = self.checked(
                    "--runs",
                    RUN,
                    "--metric",
                    "l2",
                    "--threshold",
                    "0",
                    "--threshold-for",
                    "scores",
                    "0.1",
                    *(["--check-average"] if average else []),
                )
                self.assertEqual(group["comparisons"][1], l2)

    def test_average_uses_effective_statistic_for_each_output(self):
        named = [
            "--check-error-stat-for",
            "scores",
            "max",
            "--check-error-stat-for",
            "label",
            "mean",
        ]
        flags = ["--compare", "simple", "l2", "--check-average"]
        single = self.checked("--runs", RUN, "--check-average", *named)
        group = self.checked("--runs", RUN, *flags, *named)
        self.assertEqual(group["comparisons"][0], single)
        averages = single["pairs"][0]["averages"]
        self.assertEqual(
            {a["name"]: a["decision"]["check_error_stat"] for a in averages},
            {"scores": "max", "label": "mean"},
        )
        self.assertEqual(
            self.checked(
                "run", "--load-outputs", RUN, *flags, "--check-error-stat", "elemwise", *named
            ),
            group,
        )
        self.checked("--runs", RUN, *flags, *named, "--save-accuracy-results", self.saved)
        rechecked = self.checked(
            "check", "accuracy", self.saved, *flags, "--check-error-stat", "elemwise", *named
        )
        self.assertEqual(rechecked["comparisons"][0]["pairs"][0]["averages"], averages)

    def test_average_rejects_remaining_elementwise_outputs(self):
        flags = ["--runs", RUN, "--compare", "simple", "l2", "--check-average"]
        for options in [
            ["--check-error-stat-for", "scores", "max"],
            ["--check-error-stat", "max", "--check-error-stat-for", "label", "elemwise"],
        ]:
            with self.subTest(options=options):
                self.rejected(*flags, *options, "--save-accuracy-results", self.saved)
                self.assertFalse(self.saved.exists())

    def test_recheck_native_and_polygraphy_scores_with_distinct_bounds(self):
        original = self.checked(
            "--runs",
            RUN,
            "--pair",
            "0",
            "1",
            *DISTANCE,
            "simple",
            "--check-error-stat",
            "max",
            "--l2-threshold",
            "0.1",
            "--cosine-similarity-threshold",
            "-1",
            "--save-accuracy-results",
            self.saved,
        )
        self.assertFalse(original["passed"])
        original["passed"] = True  # summaries are rebuilt from the measurements
        self.native.write_text(json.dumps(original))
        previews = []
        for source in [self.native, self.saved]:
            result = invoke("inspect", "data", source, "--all", "--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            previews.append(json.loads(result.stdout))
            self.assertFalse(self.checked("check", "accuracy", source, *DISTANCE)["passed"])
            self.assertFalse(
                self.checked("check", "accuracy", source, "--compare", "simple")["passed"]
            )
            changed = self.work / f"new-{source.name}"
            updated = self.checked(
                "check",
                "accuracy",
                source,
                "--compare",
                "simple",
                "distance_metrics",
                "--atol",
                "0.09",
                "--rtol",
                "0",
                "--check-average",
                "--l2-threshold",
                "0",
                "scores:0.1",
                "--save-accuracy-results",
                changed,
            )
            self.assertTrue(updated["passed"])
            self.assertEqual(updated["criteria"], ["simple", "l2", "cosine_similarity"])
            self.assert_group(updated, AccuracyResults.load(str(changed)))
            self.assertFalse(
                self.checked("check", "accuracy", changed, *DISTANCE, "--per-sample")["passed"]
            )
            self.rejected("check", "accuracy", source, "--compare", "snr")
        self.assertEqual(*previews)
        self.assertEqual(len(previews[0]["comparisons"]), 3)

    def test_incomplete_and_malformed_groups_are_rejected(self):
        full = self.checked("--runs", RUN, *DISTANCE)
        for key, value in [
            ("criteria", []),
            ("criteria", ["one"]),
            ("criteria", ["x", "x"]),
            ("criteria", ["", "ok"]),
            ("comparisons", []),
            ("stopped_early", True),
        ]:
            self.native.write_text(json.dumps({**full, key: value}))
            self.rejected("check", "accuracy", self.native, *DISTANCE)
            self.rejected("inspect", "data", self.native)
        nested = copy.deepcopy(full)
        nested["comparisons"][1]["stopped_early"] = True
        self.native.write_text(json.dumps(nested))
        self.rejected("check", "accuracy", self.native, "--metric", "l2")

    def test_fail_fast_finishes_every_criterion_for_the_failing_pair(self):
        funcs = [L2CompareFunc(), CosineSimilarityCompareFunc(-1), SnrCompareFunc(-10)]
        expected = Comparator.compare_accuracy(
            oracle_inputs(self.source), compare_func=funcs, fail_fast=True
        )
        group = self.checked(
            "--runs",
            RUN,
            *DISTANCE,
            "snr",
            "--cosine-similarity-threshold",
            "-1",
            "--snr-threshold",
            "-10",
            "--fail-fast",
        )
        self.assert_group(group, expected)
        self.assertTrue(group["stopped_early"])
        for report in group["comparisons"]:
            self.assertTrue(report["stopped_early"])
            self.assertEqual([pair["total"] for pair in report["pairs"]], [1, 1])
        self.native.write_text(json.dumps(group))
        self.rejected("check", "accuracy", self.native, *DISTANCE)

    def test_indexed_and_directory_replay_with_colons_and_rank_comparison(self):
        for runner in self.source["runners"]:
            for iteration in runner["iterations"]:
                iteration["outputs"]["tensors"][0]["name"] = "输出:0"
        self.native.write_text(json.dumps(self.source))
        padded = self.work / "indexed.json"
        padded.write_bytes(self.native.read_bytes() + b" " * (256 * 1024))
        parts = self.work / "parts"
        split = invoke("data", "split", self.native, "-o", parts)
        self.assertEqual(split.returncode, 0, split.stderr)
        options = [
            "--pair",
            "1",
            "0",
            "--compare",
            "simple",
            "indices",
            "l2",
            "--top-k",
            "1",
            "--l2-threshold",
            "0",
            "输出:0:0.25",
            "--atol",
            "0",
        ]
        group = self.checked("--runs", self.native, *options)
        self.assertEqual([r["passed"] for r in group["comparisons"]], [False, True, True])
        for path in (padded, parts):
            self.assertEqual(self.checked("--runs", path, *options), group)
        rank = self.checked("--runs", self.native, "--pair", "1", "0", "--top-k", "1")
        self.assertEqual(group["comparisons"][1], rank)
        human = invoke("--runs", parts, *options)
        self.assertEqual(human.returncode, 1, human.stderr)
        self.assertIn("criterion=indices", human.stdout)
        self.assertEqual(human.stdout.splitlines()[-1], "FAIL")

    def test_bilingual_cli_and_public_api(self):
        english, chinese = (
            (ROOT / "docs/MULTI_COMPARE.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        self.assertEqual(blocks(english), blocks(chinese))
        commands, joint, ranking = blocks(english, "sh")
        reports = []
        for line in [*commands.splitlines(), joint, *ranking.splitlines()]:
            prefix = "moon run cmd/moontensorcheck -- "
            self.assertTrue(line.startswith(prefix))
            args = shlex.split(line.removeprefix(prefix))
            args = [self.saved if a == "scores.json" else a for a in args]
            result = invoke(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            reports.append(json.loads(result.stdout, parse_constant=self.fail))
        first, updated, inspected, combined, ranked = reports
        self.assertTrue(combined["passed"])
        self.assertEqual(len(combined["validation"]["checks"]), 9)
        self.assertEqual(combined["accuracy"]["criteria"], ["simple", "l2"])
        self.assertEqual(ranked["criteria"], ["indices", "simple", "l2"])
        self.assertTrue(ranked["passed"])
        self.assertTrue(first["passed"] and updated["passed"])
        self.assertEqual([r["pairs"][0]["matched"] for r in updated["comparisons"]], [2, 2, 3])
        self.assertEqual(
            [r["pairs"][0]["matched"] for r in inspected["comparisons"]], [3, 3, 3]
        )
        literal = "\n".join(f"    #|{line}" for line in RUN.read_text().splitlines())
        run_consumer(
            'import { "Miiikuuu/moon_tensor_check" @mtc, }\n',
            blocks(english, "moonbit"),
            'test "compare saved distances" {\n  let input =\n'
            + literal
            + """
  let result = check_distances(input)
  assert_true(result.passed && result.criteria == ["residual", "direction"])
  assert_true(result.comparisons[0].pairs[0].matched == 2)
  assert_true(result.comparisons[1].pairs[0].matched == 3)
}
""",
        )

    def test_invalid_flags_and_mixed_modes(self):
        for args in [
            ["--compare"],
            ["--compare", "unknown"],
            ["--l2-threshold", "1"],
            [*DISTANCE, "--threshold", "1"],
            [*DISTANCE, "--metric", "l2"],
            [*DISTANCE, "--atol", "1"],
            [*DISTANCE, "--top-k", "1"],
            [*DISTANCE, "--validate", "--check-average", "--fail-fast"],
            [*DISTANCE, "--l2-threshold"],
            [*DISTANCE, "--l2-threshold", "-1"],
            [*DISTANCE, "--l2-threshold", "a:NaN"],
            [*DISTANCE, "--l2-threshold", "0", "1"],
            [*DISTANCE, "--l2-threshold", "x:1", "x:2"],
            [*DISTANCE, "--l2-threshold", ":1"],
            [*DISTANCE, "--l2-threshold", "scores:"],
            [*DISTANCE, "--l2-threshold", "missing:1"],
            [*DISTANCE, "--cosine-similarity-threshold", "-1.1"],
            [*DISTANCE, "--snr-threshold", "-1"],
            [*DISTANCE, "simple", "--check-average"],
            [*DISTANCE, "indices", "--check-average"],
            [*DISTANCE, "--check-average", "--fail-fast"],
            [*DISTANCE, "--fail-fast", "--save-accuracy-results", self.saved],
        ]:
            with self.subTest(args=args):
                self.rejected("--runs", RUN, *args)
        self.assertFalse(self.saved.exists())
        self.rejected(RUN, RUN, *DISTANCE)
        self.rejected("check", "accuracy", RUN, "--compare", "indices")
