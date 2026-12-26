# SPDX-License-Identifier: Apache-2.0
"""Inspect saved inputs, metrics and thresholds with the Polygraphy reader."""

import json
import math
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
    L2CompareFunc,
    PsnrCompareFunc,
    RunResults,
    SimpleCompareFunc,
    SnrCompareFunc,
)
from polygraphy.comparator.data_loader import StreamingDataLoader
from polygraphy.json import save_json
from polygraphy.json.serde import IterationWriter
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke

RUN = EXAMPLES / "runs/three.json"


def upstream(path, *args):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from polygraphy.tools import main; main()",
            "inspect",
            "data",
            path,
            *args,
        ],
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    return result.stdout


class InspectData(unittest.TestCase):
    def setUp(self):
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = self.work / "data.json"
        self.directory = self.work / "rows"
        self.native = self.work / "native.json"

    def inspect(self, path, *args, status=0):
        result = invoke("inspect", "data", path, *args)
        self.assertEqual(result.returncode, status, result.stderr or result.stdout[:300])
        if status:
            self.assertFalse(result.stdout)
            self.assertTrue(result.stderr)
            return result.stderr
        self.assertFalse(result.stderr)
        return result.stdout

    def document(self, path, *args):
        return json.loads(self.inspect(path, *args, "--json"), parse_constant=self.fail)

    def test_upstream_streaming_feeds_match_the_single_document(self):
        feeds = [
            {"x": np.array([i, 2.5 + i], dtype="f4"), "pairs": np.array(i, dtype="i4")}
            for i in range(5)
        ]
        save_json(feeds, str(self.data))
        with IterationWriter(str(self.directory)) as writer:
            for row in feeds:
                writer.append(row)
        (self.directory / ".bad.json").write_text("not JSON")
        (self.directory / "readme.txt").write_text("ignored")
        expected = list(StreamingDataLoader(str(self.directory)))
        self.assertEqual(len(expected), 5)
        self.assertIn("5 iterations", upstream(self.directory, "--all"))
        for args in [(), ("-a", "--histogram", "-s", "-n", "1")]:
            report = self.document(self.directory, *args)
            self.assertEqual(report, self.document(self.data, *args))
            self.assertEqual(report["kind"], "inputs")
            self.assertEqual(report["runner_count"], 0)
            self.assertEqual(report["iteration_count"], len(expected))
            self.assertEqual(len(report["samples"]), len(expected) if args else 1)
            for i, sample in enumerate(report["samples"]):
                self.assertEqual(sample["iteration"], i)
                self.assertNotIn("runner", sample)
                row = sample["tensors"][0]
                self.assertEqual(row["mean"], float(expected[i]["x"].mean()))
                if args:
                    self.assertEqual(row["values"], [i])
                    self.assertEqual(sum(row["histogram"]), 2)

    def test_first_input_only_still_validates_hidden_iterations(self):
        self.directory.mkdir()
        a = self.directory / "a.json"
        b = self.directory / "b.json"
        a.write_text("{}")
        self.assertEqual(self.document(self.directory)["kind"], "inputs")
        sample = {"AccuracyResults": np.array([12]), "runners": np.array([13])}
        save_json([sample, {}, sample], str(b))
        report = self.document(self.directory, "--all")
        self.assertEqual(report["iteration_count"], 4)
        self.assertEqual([len(s["tensors"]) for s in report["samples"]], [0, 2, 0, 2])
        b.write_bytes(RUN.read_bytes())
        self.assertIn(str(b), self.inspect(self.directory, status=2))
        a.write_bytes(RUN.read_bytes())
        save_json(sample, str(b))
        self.assertIn(str(b), self.inspect(self.directory, status=2))
        a.write_text("{}")
        b.write_text("broken")
        self.assertIn(str(b), self.inspect(self.directory, status=2))

    def test_line_wrapping_keeps_nonfinite_tokens_and_long_previews(self):
        values = np.arange(4096, dtype="f4")
        values[:3] = [np.nan, np.inf, -np.inf]
        save_json({"x": values}, str(self.data))
        expected = self.document(self.data, "-n", "-1")["samples"][0]["tensors"][0]["values"]
        self.assertEqual(expected[:3], ["NaN", "Infinity", "-Infinity"])
        for width in (1, 20, 1_000_000):
            output = self.inspect(self.data, "-n", "-1", "--line-width", str(width))
            numeric = output.split("values=", maxsplit=1)[1]
            self.assertEqual(json.loads(numeric, parse_constant=self.fail), expected)

    def test_mixed_feed_batches_and_plain_output(self):
        inputs = {
            "tensors": [{"name": "x", "shape": [4], "dtype": "float32", "data": [1, 2, 3, 4]}]
        }
        self.data.write_text(json.dumps(inputs))
        self.assertEqual(self.document(self.data)["kind"], "tensors")
        self.directory.mkdir()
        (self.directory / "00.json").write_text(json.dumps(inputs))
        (self.directory / "01.json").write_text(json.dumps({"inputs": [inputs, inputs]}))
        self.native.write_text(json.dumps({"inputs": [inputs] * 3}))
        self.assertEqual(
            self.document(self.directory, "-a"), self.document(self.native, "--all")
        )
        self.assertEqual(
            self.document(self.data, "-s", "-n", "2"),
            self.document(self.data, "--show-values", "--num-items", "2"),
        )
        unwrapped = self.inspect(self.data, "-n", "-1", "--line-width", "-1")
        self.assertIn("values=[1,2,3,4]", unwrapped)
        wrapped = self.inspect(self.data, "-s", "--line-width", "14")
        self.assertIn("values=[1,\n", wrapped)
        self.assertEqual("".join(wrapped.split()), "".join(unwrapped.split()))
        for flags in [
            ("-n", "-2"),
            ("-n", "1", "--num-items", "2"),
            ("--line-width", "0"),
            ("--line-width", "-2"),
            ("--line-width", "3", "--line-width", "3"),
        ]:
            self.inspect(self.data, *flags, status=2)

    def assert_scores(self, saved, doc):
        self.assertEqual(doc["kind"], "accuracy")
        for expected, actual in zip(saved, doc["comparisons"], strict=True):
            self.assertEqual(bool(expected), actual["passed"])
            self.assertEqual(expected.aggregation, actual["aggregation"])
            for key, pair in zip(expected.keys(), actual["pairs"], strict=True):
                self.assertEqual((pair["reference"], pair["actual"]), key)
                self.assertEqual(
                    (pair["matched"], pair["mismatched"], pair["total"]), expected.stats(key)
                )
                for i, (row, sample) in enumerate(
                    zip(expected[key], pair["iterations"], strict=True)
                ):
                    self.assertEqual(sample["iteration"], i)
                    self.assertEqual(sample["passed"], all(row.values()))
                    for (name, score), item in zip(row.items(), sample["outputs"], strict=True):
                        self.assertEqual(item["name"], name)
                        self.assertEqual(item["passed"], bool(score))
                        if isinstance(score, bool):
                            self.assertEqual(set(item), {"name", "passed"})
                        elif "metric" in item:
                            (value,) = score.metric_values().values()
                            if not math.isfinite(value):
                                value = json.dumps(value)
                            self.assertEqual(item["metric"]["value"], value)
                            self.assertEqual(
                                item["metric"]["threshold"], score.thresholds.threshold
                            )
                        else:
                            summary = item["summary"]
                            self.assertEqual(summary["passed"], bool(score))
                            self.assertEqual(
                                summary["check_error_stat"], score.thresholds.check_error_stat
                            )
                            for stat, values in summary["values"].items():
                                for axis, value in zip(("abs", "rel"), values, strict=True):
                                    expected_value = score.metric_values()[f"{stat}_{axis}diff"]
                                    self.assertEqual(
                                        value,
                                        expected_value
                                        if math.isfinite(expected_value)
                                        else json.dumps(expected_value),
                                    )
                if expected.aggregation == "average":
                    results = expected.average_results(key)
                    self.assertEqual(pair["passed"], all(results.values()))
                    self.assertEqual(
                        [avg["passed"] for avg in pair["averages"]],
                        list(map(bool, results.values())),
                    )

    def test_native_and_saved_averages_keep_individual_outcomes(self):
        result = invoke(
            "--runs",
            RUN,
            "--pair",
            "0",
            "1",
            "--metric",
            "l2",
            "--threshold",
            "0.1",
            "--check-average",
            "--save-accuracy-results",
            self.data,
            "--json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        report["passed"] = report["pairs"][0]["passed"] = False
        report["pairs"][0]["matched"] = 0
        self.native.write_text(json.dumps(report))
        preview = self.document(self.native)
        report["pairs"][0]["iterations"][0]["checks"][0]["metric"]["value"] = math.nan
        report["pairs"][0]["reference"] = "AccuracyResults"
        self.native.write_text(json.dumps(report))
        self.inspect(self.native, status=2)
        self.native.write_text(result.stdout)
        self.assertEqual(preview, self.document(self.data))
        comparison = preview["comparisons"][0]
        self.assertTrue(comparison["passed"])
        pair = comparison["pairs"][0]
        self.assertEqual((pair["matched"], pair["total"]), (2, 3))
        self.assertEqual(len(pair["iterations"]), 1)
        self.assertAlmostEqual(pair["averages"][0]["metric"]["value"], 0.25 / 3)
        saved = AccuracyResults.load(str(self.data))
        self.assert_scores(saved, self.document(self.native, "--all"))
        self.assert_scores(saved, self.document(self.data, "-a"))
        for out in [self.inspect(self.data, "--all"), upstream(self.data, "-a")]:
            self.assertIn("2/3 iteration(s) matched", out)
            self.assertIn("PASSED", out)
            self.assertIn("FAILED", out)
            self.assertIn("l2_norm=0.25", out)
        self.assertNotIn("iteration=1", self.inspect(self.native))
        for flags in [("--histogram",), ("-n", "1"), ("-s",), ("--line-width", "15")]:
            self.inspect(self.data, *flags, status=2)

    def test_all_polygraphy_criteria_and_nonfinite_scores(self):
        runs = RunResults()
        for name, values in [("ref", [1, 1]), ("candidate", [1, 2]), ("third", [0.5, 1])]:
            runs.add(
                [{'quoted" key :Infinity, :NaN 进度': np.array([1.0, x, 3.0])} for x in values],
                runner_name=name,
            )
        funcs = [
            L2CompareFunc(),
            CosineSimilarityCompareFunc(),
            PsnrCompareFunc(),
            SnrCompareFunc(),
            SimpleCompareFunc(check_error_stat="quantile", error_quantile=0.75),
        ]
        for avg in (False, True):
            saved = Comparator.compare_accuracy(runs, compare_func=funcs, check_average=avg)
            saved.save(str(self.data))
            with self.data.open("a") as out:
                out.write(" " * (256 * 1024))
            self.assert_scores(saved, self.document(self.data, "--all"))
            save_json(saved[-1], str(self.native))
            self.assert_scores([saved[-1]], self.document(self.native, "--all"))
            self.assertIn("quantile_absdiff", self.inspect(self.native, "--all"))

    def test_elementwise_and_bare_verdicts_are_inspectable(self):
        result = invoke("--runs", RUN, "--save-accuracy-results", self.data, "--json")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.native.write_text(result.stdout)
        for path in (self.data, self.native):
            comparison = self.document(path, "-a")["comparisons"][0]
            self.assertFalse(comparison["passed"])
            self.assertIn("elemwise", self.inspect(path))
        saved = AccuracyResults.load(str(self.data))
        self.assert_scores(saved, self.document(self.data, "--all"))
        doc = json.loads(self.data.read_text())
        for pair in doc["lst"][0]["lst"]:
            pair[1][0] = {"only": False, "rank": True}
        self.data.write_text(json.dumps(doc))
        self.assert_scores(
            AccuracyResults.load(str(self.data)), self.document(self.data, "--all")
        )
        self.assertIn('"only" | FAILED', self.inspect(self.data))

    def test_reject_corrupt_saved_results_and_incomplete_runs(self):
        result = invoke("--runs", RUN, "--fail-fast", "--json")
        self.assertEqual(result.returncode, 1)
        self.native.write_text(result.stdout)
        self.inspect(self.native, status=2)
        result = invoke(
            "--runs", RUN, "--metric", "l2", "--save-accuracy-results", self.data, "--json"
        )
        self.assertIn(result.returncode, [0, 1], result.stderr)
        original = self.data.read_bytes()
        self.directory.mkdir()
        (self.directory / "scores.json").write_bytes(original)
        self.inspect(self.directory, status=2)
        for change in ("negative", "unsupported", "empty", "duplicate"):
            document = json.loads(original)
            group = document["lst"][0]
            score = group["lst"][-1][1][-1]["scores"]
            if change == "negative":
                score["thresholds"]["threshold"] = -1
            if change == "unsupported":
                score["polygraphy_class"] = "UnknownScore"
            if change == "empty":
                group["lst"] = []
            text = json.dumps(document)
            if change == "duplicate":
                text = text.replace('"lst":', '"lst":[],"lst":', 1)
            self.data.write_text(text)
            self.inspect(self.data, status=2)
