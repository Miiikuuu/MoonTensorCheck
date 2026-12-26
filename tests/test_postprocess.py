# SPDX-License-Identifier: Apache-2.0

"""Check global and per-output postprocessing against the Polygraphy pipeline."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import Comparator, RunResults, TopKPostprocessFunc
from polygraphy.json.serde import IterationWriter
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke

SAMPLE = EXAMPLES / "runs/three.json"


class Postprocessing(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.root = Path(directory.name)
        self.path = self.root / "runs.json"

    def report(self, *args):
        result = invoke("--runs", *args, "--json")
        self.assertEqual(result.stderr, "")
        data = json.loads(result.stdout, parse_constant=self.fail)
        self.assertEqual(result.returncode, int(not data["passed"]))
        return data

    def test_polygraphy_global_named_axes_and_colons_on_all_criteria(self):
        runs = RunResults()
        for i in range(3):
            runs.add(
                [
                    {
                        "class:0": np.array([[3, 2 + i, 4], [4, 7, j]], dtype=np.float32),
                        "out": np.array([[1, j + i], [i, j]], dtype=np.float32),
                        "untouched": np.array([j], dtype=np.int32),
                    }
                    for j in (0, 1, 5)
                ],
                runner_name=f"model{i}",
            )
        runs.save(str(self.path))
        with self.path.open("a") as out:
            out.write(" " * (256 * 1024))
        parts = self.root / "parts"
        with IterationWriter(str(parts)) as writer:
            for row in runs.split():
                writer.append(row)
        original = self.path.read_bytes()
        cases = [
            (["class:0:top-1,axis=-2", "out:top-12"], {"class:0": (1, -2), "out": 12}),
            (
                ["top-1,axis=0", "class:0:top-2", "untouched:top-0"],
                {"": (1, 0), "class:0": 2, "untouched": 0},
            ),
            (["top-1"], {"": 1}),
            (["top-0"], {"": 0}),
        ]
        selected = ["--compare", "indices", "simple", "distance_metrics"]
        for i, (args, options) in enumerate(cases):
            upstream = Comparator.postprocess(
                RunResults.load(str(self.path)), TopKPostprocessFunc(options)
            )
            # NumPy returns platform integer indices. The native API uses int32.
            for name in upstream.keys():
                for sample in upstream[name]:
                    for key, value in sample.items():
                        if options.get(key, options.get("")):
                            sample[key] = value.astype(np.int32)
            reference = self.root / f"expected-{i}.json"
            upstream.save(str(reference))
            expected = self.report(reference, *selected)
            for source, flag in [(self.path, "--postprocess"), (parts, "--postprocess-func")]:
                with self.subTest(source=source.name, options=options):
                    self.assertEqual(self.report(source, flag, *args, *selected), expected)
        self.assertEqual(self.path.read_bytes(), original)

    def test_postprocess_is_shared_but_top_k_is_local_to_indices(self):
        selected = ["--compare", "indices", "simple", "l2"]
        local = self.report(SAMPLE, *selected, "--top-k", "1")
        self.assertEqual([r["passed"] for r in local["comparisons"]], [True, False, False])
        shared = self.report(SAMPLE, *selected, "--postprocess", "scores:top-1")
        self.assertTrue(shared["passed"])
        self.assertEqual([r["passed"] for r in shared["comparisons"]], [True, True, True])
        scalar = self.report(SAMPLE, "--metric", "l2", "--postprocess", "scores:top-1")
        self.assertEqual(shared["comparisons"][2], scalar)

    def test_postprocess_before_validation_and_stop_before_invalid_later_shape(self):
        runs = RunResults()
        for name, values in (("ref", [1, np.nan]), ("gpu", [1, 2])):
            runs.add([{"x": np.array([values])}, {"x": np.array([3])}], runner_name=name)
        runs.save(str(self.path))
        self.assertFalse(self.report(self.path, "--validate")["passed"])
        self.assertTrue(
            self.report(self.path, "--validate", "--postprocess", "top-1")["passed"]
        )
        flags = ["--postprocess", "top-1,axis=1"]
        early = self.report(self.path, *flags, "--fail-fast")
        self.assertFalse(early["passed"])
        self.assertTrue(early["stopped_early"])
        self.assertEqual(early["first_iteration"], 0)
        result = invoke("--runs", self.path, *flags)
        self.assertEqual(result.returncode, 2)
        self.assertIn("runner 0 (ref), iteration 1", result.stderr)
        self.assertIn("axis", result.stderr)

    def test_prevent_accidental_double_ranking_and_bad_settings(self):
        for args in [
            [],
            ["other"],
            ["top-"],
            ["top--1"],
            ["top-0,axis=0"],
            ["top-2,axis="],
            ["top-1,axis=0,axis=1"],
            ["top-2,0"],
            ["top-2,axis=-9"],
            ["top-3", "top-1"],
            ["scores:top-2", "scores:top-1"],
            [":top-3"],
            ["missing:top-1"],
            ["top-1", "--top-k", "2"],
        ]:
            with self.subTest(args=args):
                result = invoke("--runs", SAMPLE, "--postprocess", *args)
                self.assertEqual(result.returncode, 2, result.stdout[:200])
                self.assertIn("error:", result.stderr)
                self.assertEqual(result.stdout, "")
        for args in [("check", "accuracy", SAMPLE), (SAMPLE, SAMPLE)]:
            result = invoke(*args, "--postprocess", "top-1")
            self.assertEqual(result.returncode, 2)
            self.assertIn("--postprocess", result.stderr)
