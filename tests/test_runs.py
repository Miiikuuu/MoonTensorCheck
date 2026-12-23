# SPDX-License-Identifier: Apache-2.0

"""Compare materialized multi-runner results with NVIDIA Polygraphy."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import (
    Comparator,
    CosineSimilarityCompareFunc,
    L2CompareFunc,
    RunResults,
    SimpleCompareFunc,
)
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke

RUN = EXAMPLES / "runs" / "three.json"


def oracle_inputs(document):
    runs = RunResults()
    for runner in document["runners"]:
        samples = [
            {
                t["name"]: np.asarray(t["data"], dtype=np.float64).reshape(t["shape"])
                for t in sample["outputs"]["tensors"]
            }
            for sample in runner["iterations"]
        ]
        runs.add(samples, runner_name=runner["name"])
    return runs


class RunParity(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(RUN.read_text(encoding="utf8"))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name, "runs.json")

    def call(self, *args, document=None):
        self.path.write_text(
            json.dumps(document if document is not None else self.doc), encoding="utf8"
        )
        return invoke("--runs", self.path, *args, "--json")

    def report(self, *args):
        result = self.call(*args)
        self.assertEqual(result.stderr, "")
        report = json.loads(result.stdout, parse_constant=self.fail)
        self.assertEqual(result.returncode, int(not report["passed"]))
        return report

    def test_counts_averages_and_thresholds(self):
        runs = oracle_inputs(self.doc)
        for mode in ("l2", "cosine", "max", "mean", "median", "quantile"):
            if mode in ("l2", "cosine"):
                threshold = 0.1 if mode == "l2" else 0.99999
                func = (L2CompareFunc if mode == "l2" else CosineSimilarityCompareFunc)(
                    threshold
                )
                field = "l2_norm" if mode == "l2" else "cosine_similarity"
                args = ["--metric", mode, "--threshold", str(threshold)]
                order = [(0, 1), (1, 2)]
            else:
                func = SimpleCompareFunc(check_error_stat=mode, atol=0.1, rtol=0.0)
                field = None
                args = ["--check-error-stat", mode, "--atol", "0.1", "--rtol", "0"]
                # SimpleCompareFunc takes its relative denominator second.
                order = [(1, 0), (2, 1)]
            for average in (False, True):
                with (
                    self.subTest(mode=mode, average=average),
                    G_LOGGER.verbosity(G_LOGGER.CRITICAL),
                ):
                    result = self.report(*args, *(["--check-average"] if average else []))
                    (expected,) = Comparator.compare_accuracy(
                        runs, comparisons=order, compare_func=func, check_average=average
                    )
                    self.assertIs(result["passed"], bool(expected))
                    self.assertEqual(
                        result["aggregation"], "average" if average else "per_sample"
                    )
                    self.assertEqual(len(result["pairs"]), 2)
                    for i, (key, rows) in enumerate(expected.items()):
                        pair = result["pairs"][i]
                        self.assertEqual(
                            [pair["reference_index"], pair["actual_index"]], [i, i + 1]
                        )
                        self.assertEqual(
                            (pair["matched"], pair["mismatched"], pair["total"]),
                            expected.stats(key),
                        )
                        self.assertEqual(
                            [r["passed"] for r in pair["iterations"]],
                            [all(r.values()) for r in rows],
                        )
                        if not average:
                            self.assertNotIn("averages", pair)
                            continue
                        outputs = expected.average_results(key)
                        self.assertEqual(pair["passed"], all(outputs.values()))
                        for output in pair["averages"]:
                            sample = outputs[output["name"]]
                            self.assertEqual(output["passed"], bool(sample))
                            self.assertEqual(output["count"], 3)
                            if field:
                                self.assertAlmostEqual(
                                    output["metric"]["value"], getattr(sample, field), places=13
                                )
                            else:
                                for channel in ("abs", "rel"):
                                    self.assertAlmostEqual(
                                        output["decision"][f"{channel}_diff"],
                                        getattr(sample, f"{mode}_{channel}diff"),
                                        places=13,
                                    )

    def test_fail_fast_and_subset(self):
        result = self.report("--fail-fast")
        self.assertEqual(
            (result["first_iteration"], result["first_pair"], result["first_failure"]),
            (0, 1, "scores"),
        )
        self.assertTrue(result["stopped_early"])
        with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
            (expected,) = Comparator.compare_accuracy(
                oracle_inputs(self.doc), compare_func=L2CompareFunc(), fail_fast=True
            )
        self.assertEqual(
            [pair["total"] for pair in result["pairs"]],
            [len(rows) for rows in expected.values()],
        )
        subset = self.report(
            "--pair", "0", "1", "--metric", "l2", "--threshold", "0.1", "--check-average"
        )
        self.assertTrue(subset["passed"])
        self.assertEqual(subset["pairs"][0]["mismatched"], 1)
        self.assertEqual(len(subset["pairs"]), 1)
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
        )
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout.splitlines()[-1], "PASS")
        self.assertNotIn("FAIL", result.stdout)
        self.assertIn("iteration=1", result.stdout)
        self.assertTrue(self.report("--top-k", "1")["passed"])
        self.assertIn(
            "indices", self.report("--indices")["pairs"][0]["iterations"][0]["checks"][0]
        )

    def test_validation(self):
        self.doc["runners"][1]["iterations"][1]["outputs"]["tensors"][0]["data"][0] = "NaN"
        for check_nan in (False, True):
            for check_inf in (False, True):
                args = ["--validate"]
                if not check_nan:
                    args.append("--no-check-nan")
                if check_inf:
                    args.append("--check-inf")
                with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
                    expected = Comparator.validate(
                        oracle_inputs(self.doc), check_nan=check_nan, check_inf=check_inf
                    )
                result = self.report(*args)
                self.assertEqual(result["passed"], bool(expected))
                self.assertEqual(len(result["checks"]), 9)
        short = self.report("--validate", "--fail-fast")
        self.assertEqual(len(short["checks"]), 5)
        self.assertEqual(short["checks"][-1]["runner_index"], 1)
        self.assertEqual(short["checks"][-1]["iteration"], 1)
        nan = self.report("--metric", "l2", "--check-average")
        self.assertFalse(nan["passed"])
        self.assertEqual(nan["pairs"][0]["averages"][0]["metric"]["value"], "NaN")

    def test_bad_inputs_are_errors(self):
        for args in (
            ("--pair", "0", "0"),
            ("--pair", "0", "3"),
            ("--pair", "-1", "1"),
            ("--pair", "0", "1", "--pair", "0", "1"),
            ("--pair", "0"),
            ("--check-average",),
            ("--check-average", "--indices"),
            ("--check-average", "--fail-fast", "--metric", "l2"),
            ("--validate", "--pair", "0", "1"),
            ("--validate", "--check-average"),
            ("--validate", "--metric", "l2"),
        ):
            with self.subTest(args=args):
                self.assertEqual(self.call(*args).returncode, 2)
        for flag in ("--fail-fast", "--check-average", "--pair"):
            self.assertEqual(invoke(RUN, RUN, flag).returncode, 2)
        for change in ("ragged", "runtime", "empty", "bad_tensor", "blank", "incompatible"):
            doc = copy.deepcopy(self.doc)
            runner = doc["runners"][1]
            row = runner["iterations"][1]
            match change:
                case "ragged":
                    runner["iterations"].pop()
                case "runtime":
                    row["runtime"] = -0.1
                case "empty":
                    doc["runners"] = []
                case "bad_tensor":
                    row["outputs"]["tensors"][0]["data"] = []
                case "blank":
                    runner["name"] = " "
                case "incompatible":
                    row["outputs"]["tensors"][0]["shape"] = [1, 2]
            with self.subTest(change=change):
                self.assertEqual(
                    self.call("--metric", "l2", "--check-average", document=doc).returncode, 2
                )


if __name__ == "__main__":
    unittest.main()
