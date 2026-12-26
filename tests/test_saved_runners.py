# SPDX-License-Identifier: Apache-2.0

"""Replay independent result columns with no model installation or inference."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import AccuracyResults, RunResults
from polygraphy.json.serde import IterationWriter
from polygraphy.logger import G_LOGGER

from array_support import tensor
from cli_support import EXAMPLES, invoke

SAMPLE = EXAMPLES / "runs/three.json"


def column(name, values):
    return {
        "name": name,
        "iterations": [
            {"outputs": {"tensors": [tensor("scores", [1, value])]}} for value in values
        ],
    }


def save(path, *columns, pad=False):
    text = json.dumps({"runners": columns}, ensure_ascii=False)
    path.write_text(text + (" " * (256 * 1024) if pad else ""), encoding="utf8")
    return path


def poly_column(path, name, values, *, directory=False):
    runs = RunResults()
    runs.add([{"scores": np.array([1.0, x])} for x in values], runner_name=name)
    if directory:
        with IterationWriter(str(path)) as writer:
            for row in runs.split():
                writer.append(row)
    else:
        runs.save(str(path))
    return path


class SavedRunners(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(temp.name)
        self.a = self.work / "baseline.json"
        self.b = self.work / "candidate.json"
        self.out = self.work / "scores.json"

    def checked(self, *args):
        result = invoke(*args, "--json")
        self.assertEqual(result.stderr, "")
        report = json.loads(result.stdout, parse_constant=self.fail)
        self.assertEqual(result.returncode, int(not report["passed"]))
        return report

    def invalid(self, *args):
        result = invoke("run", *args)
        self.assertEqual(result.returncode, 2, result.stdout[:200])
        self.assertIn("error:", result.stderr)
        self.assertEqual(result.stdout, "")
        return result.stderr

    def test_sources_are_runner_columns_and_runs_are_additional_samples(self):
        a, b, c = json.loads(SAMPLE.read_text())["runners"]
        save(self.a, a)
        save(self.b, b, c, pad=True)
        for flags in [
            [],
            ["--validate"],
            ["--fail-fast"],
            ["--pair", "2", "0", "--metric", "l2"],
            ["--compare", "distance_metrics", "--check-average"],
            ["--postprocess", "scores:top-1", "--compare", "indices", "simple"],
        ]:
            with self.subTest(flags=flags):
                expected = self.checked("--runs", SAMPLE, *flags)
                for files in [
                    ["--load-outputs", self.a, self.b],
                    ["--load-results", self.a, "--load-outputs", self.b, "--stream"],
                ]:
                    self.assertEqual(self.checked("run", *files, *flags), expected)
                self.assertEqual(
                    self.checked("run", "--load-results", SAMPLE, *flags), expected
                )
        repeated = self.checked("--runs", SAMPLE, SAMPLE)
        self.assertEqual([r["total"] for r in repeated["pairs"]], [6, 6])
        self.assertTrue(self.checked("run", "--load-outputs", self.a, "--validate")["passed"])
        self.invalid("--load-outputs", self.a)

    def test_mix_polygraphy_directory_and_native_batches_with_different_boundaries(self):
        x = [float(i + 2) for i in range(260)]
        y = x.copy()
        y[129] += 0.25
        first = save(self.a, column("cpu", x), pad=True)
        parts = self.work / "parts"
        parts.mkdir()
        for i, (start, end) in enumerate([(0, 31), (31, 157), (157, 260)]):
            save(parts / f"{i}.json", column("gpu", y[start:end]))
        oracle = save(self.b, column("cpu", x), column("gpu", y))
        options = ["--compare", "distance_metrics", "--l2-threshold", "0.01"]
        expected = self.checked("--runs", oracle, *options)
        self.assertEqual(expected["comparisons"][0]["first_iteration"], 129)
        for source in [
            parts,
            poly_column(self.work / "gpu.json", "gpu", y),
            poly_column(self.work / "iterations", "gpu", y, directory=True),
        ]:
            result = self.checked("run", "--load-outputs", first, source, *options)
            self.assertEqual(result, expected)

    def test_upstream_cli_and_saved_scores(self):
        poly_column(self.a, "cpu", [2, 2, 2])
        poly_column(self.b, "gpu", [2, 2.25, 2])
        flags = [
            "run",
            "--load-outputs",
            self.a,
            self.b,
            "--compare",
            "distance_metrics",
            "--l2-threshold",
            "0.1",
            "--cosine-similarity-threshold",
            "0.99",
            "--check-average",
            "--save-accuracy-results",
        ]
        expected = self.work / "oracle.json"
        ref = subprocess.run(
            [
                sys.executable,
                "-c",
                "from polygraphy.tools import main; main()",
                *flags,
                expected,
            ],
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(ref.returncode, 0, ref.stderr + ref.stdout)
        result = self.checked(*flags, self.out)
        self.assertTrue(result["passed"])
        upstream = AccuracyResults.load(str(expected))
        native = AccuracyResults.load(str(self.out))
        self.assertEqual(len(native), 2)
        for actual, reference, field in zip(
            native, upstream, ["l2_norm", "cosine_similarity"], strict=True
        ):
            self.assertEqual(list(actual.keys()), list(reference.keys()))
            self.assertEqual(actual.aggregation, reference.aggregation)
            self.assertEqual(actual.stats(), reference.stats())
            for left, right in zip(
                actual[("cpu", "gpu")], reference[("cpu", "gpu")], strict=True
            ):
                a, b = left["scores"], right["scores"]
                self.assertEqual(bool(a), bool(b))
                self.assertAlmostEqual(getattr(a, field), getattr(b, field))
        self.assertFalse(
            self.checked("check", "accuracy", self.out, "--compare", "l2", "--per-sample")[
                "passed"
            ]
        )

    def test_raw_tensor_sets_and_numpy_files_are_single_runner_sources(self):
        a = self.work / "left.npy"
        b = self.work / "right.npz"
        np.save(a, np.arange(10, dtype=np.float32))
        np.savez(b, array=np.arange(10, dtype=np.float32))
        report = self.checked("run", "--load-outputs", a, b)
        self.assertTrue(report["passed"])
        pair = report["pairs"][0]
        self.assertEqual((pair["reference"], pair["actual"]), (str(a), str(b)))
        raw = EXAMPLES / "regression"
        flags = ["run", "--load-results", raw / "reference.json", raw / "pass.json"]
        self.assertTrue(self.checked(*flags)["passed"])

    def test_detect_misaligned_lengths_and_source_layout_before_publishing(self):
        save(self.a, column("ref", [1, 2]))
        save(self.b, column("gpu", [1, 2, 3]))
        for order in [(self.a, self.b), (self.b, self.a)]:
            message = self.invalid(
                "--load-outputs", *order, "--save-accuracy-results", self.out
            )
            self.assertIn("different iteration counts", message)
            self.assertFalse(self.out.exists())
        first, second = self.work / "first", self.work / "second"
        first.mkdir()
        second.mkdir()
        # The overall order stays A,B,C but B changes sources mid-run.
        a, b, c = (column(name, [1]) for name in "ABC")
        save(first / "0.json", a, b)
        save(first / "1.json", a)
        save(second / "0.json", c)
        save(second / "1.json", b, c)
        self.assertIn("runner count", self.invalid("--load-outputs", first, second))

    def test_early_failure_validates_active_files_without_opening_later_ones(self):
        self.a.mkdir()
        self.b.mkdir()
        for path, name, n in [(self.a, "cpu", 1), (self.b, "gpu", 2)]:
            save(path / "1.json", column(name, [n]))
            (path / "2.json").write_text("unreadable later sample")
        args = ["--load-results", self.a, self.b]
        self.assertTrue(self.checked("run", *args, "--fail-fast")["stopped_early"])
        self.invalid(*args)
        raw = column("gpu", [2] * 140)
        raw["iterations"][-1]["outputs"]["tensors"][0]["shape"] = [3]
        a = save(self.work / "active-a.json", column("cpu", [1] * 140), pad=True)
        b = save(self.work / "active-b.json", raw, pad=True)
        self.invalid("--load-outputs", a, b, "--fail-fast")

    def test_reject_live_options_without_a_model(self):
        self.invalid("--load-outputs")
        self.invalid("--load-results", "--json")
        for args in [
            ["--load-input-data", self.a],
            ["--iterations", "2"],
            ["--warm-up", "1"],
            ["--name", "new"],
            ["--save-input-data", self.out],
            ["--save-results", self.out],
            ["--onnxrt"],
            ["--trt"],
            ["--polygraphy"],
        ]:
            with self.subTest(args=args):
                self.invalid("--load-outputs", SAMPLE, *args)
                self.assertFalse(self.out.exists())
