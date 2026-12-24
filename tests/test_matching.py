# SPDX-License-Identifier: Apache-2.0
"""Check explicit mappings, Polygraphy fallbacks and relaxed shape matching."""

import json
import shlex
import tempfile
import unittest
from itertools import permutations
from pathlib import Path

import numpy as np
from consumer_support import blocks, run_consumer
from polygraphy import util
from polygraphy.comparator import IterationResult, SimpleCompareFunc
from polygraphy.comparator.compare import default_find_output_func
from polygraphy.logger import G_LOGGER

from cli_support import ROOT, invoke

AUTO = ["--match-outputs", "polygraphy"]
RELAX = ["--no-shape-check"]
EXACT = ["--atol", "0", "--rtol", "0"]


def tensor(name, values):
    a = np.array(values, dtype=np.float64)
    return {
        "name": name,
        "dtype": "float64",
        "shape": list(a.shape),
        "data": a.ravel().tolist(),
    }


def outputs(mapping):
    return {"tensors": [tensor(name, a) for name, a in mapping.items()]}


class MatchOutputs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.ref = self.root / "ref.json"
        self.actual = self.root / "actual.json"

    def call(self, *args, status=0):
        p = invoke(*args)
        self.assertEqual(p.returncode, status, f"{args}\n{p.stderr}\n{p.stdout}")
        return p.stdout if status != 2 else p.stderr

    def pair(self, left, right, *args, status=0):
        self.ref.write_text(json.dumps(outputs(left)))
        self.actual.write_text(json.dumps(outputs(right)))
        return json.loads(self.call(self.ref, self.actual, *args, "--json", status=status))

    def test_match_oracle_and_keep_exact_names_first(self):
        left = {"OUT": [1, 2], "cat": [3], "scores": [4], "z": [5]}
        right = {"cat": [3], "head/out:0": [1, 2], "score": [4], "last": [5]}
        self.pair(left, right, status=1)
        actual = self.pair(left, right, *AUTO, *EXACT)
        a = IterationResult(left, runner_name="a")
        b = IterationResult(right, runner_name="b")
        for i, check in enumerate(actual["checks"]):
            name = check["name"]
            expected = default_find_output_func(name, i, b, a)
            match = check.get("alignment")
            self.assertEqual([match["actual_name"] if match else name], expected)
        self.assertEqual(actual["checks"][3]["alignment"]["matched_by"], "position")
        text = self.call(self.ref, self.actual, *AUTO)
        self.assertIn('actual="head/out:0" matched_by=substring', text)
        self.assertIn('actual="last" matched_by=position', text)

    def test_bilingual_commands_and_consumer(self):
        english, chinese = (
            (ROOT / "docs/MATCHING.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        self.assertEqual(blocks(english), blocks(chinese))
        commands = "\n".join(blocks(english, "sh")).splitlines()
        for line, method, status in zip(
            commands, ["explicit", "substring", "explicit"], [0, 0, 1], strict=True
        ):
            args = shlex.split(line)
            self.assertEqual(args[:4], ["moon", "run", "cmd/moontensorcheck", "--"])
            left, right = (ROOT / p for p in args[4:6])
            doc = json.loads(self.call(left, right, *args[6:], status=status))
            scores, confidence = doc["checks"]
            self.assertEqual(scores["alignment"]["matched_by"], method)
            self.assertEqual(scores["alignment"]["permutation"], [1, 0])
            self.assertEqual(scores["actual"]["shape"], [3, 2])
            self.assertEqual(confidence["alignment"]["shape_action"], "reshape")
            if status:
                self.assertEqual(doc["first_failure"], "scores")
                sample = scores["stats"]["samples"][0]
                self.assertEqual(sample["index"], [1, 2])
                self.assertEqual((sample["reference"], sample["actual"]), (6, 9))
        run_consumer(
            'import { "Miiikuuu/moon_tensor_check" @mtc, }\n',
            blocks(english, "moonbit"),
            """
test "match the renamed scores" {
  let left = @mtc.from_tensors([
    {name: "scores", dtype: "float32", shape: [2], data: [1,2]},
  ])
  let right = @mtc.from_tensors([
    {name: "HEAD/SCORES:0", dtype: "float32", shape: [2,1], data: [1,2]},
  ])
  assert_true(check_scores(left, right).passed)
}
""",
        )

    def test_preserve_unmatched_and_do_not_use_an_output_twice(self):
        report = self.pair(
            {"loss": [1], "loss:0": [1]},
            {"loss:0": [1], "rest": [1]},
            *AUTO,
            status=1,
        )
        self.assertEqual(
            [c["status"] for c in report["checks"]], ["missing", "pass", "unexpected"]
        )
        report = self.pair({"a1": [1], "a2": [1]}, {"a": [1]}, *AUTO, status=1)
        self.assertEqual(report["first_failure"], "a2")

    def test_explicit_swap_uses_reference_tolerances(self):
        flags = ["--match-output", "x", "y", "--match-output", "y", "x"]
        left, right = {"x": [2], "y": [5]}, {"x": [5], "y": [2.25]}
        report = self.pair(left, right, *flags, *EXACT, "--atol-for", "x", "0.25")
        self.assertEqual(report["checks"][0]["alignment"]["actual_name"], "y")
        self.pair(left, right, *flags, *EXACT, "--atol-for", "y", "0.25", status=1)
        self.pair(left, right, *flags, "--metric", "l2", "--threshold-for", "x", "0.25")

    def test_permutations_and_reshapes_match_polygraphy(self):
        checks = SimpleCompareFunc(check_shapes=False, atol=0, rtol=0)
        rng = np.random.default_rng(55)
        cases = []
        for shape in [(2, 3, 4), (1, 2, 3, 2), (2, 1, 3, 4), (2, 3, 2, 3)]:
            cases += [(shape, target) for target in sorted(set(permutations(shape)))]
        cases += [((2, 6), (3, 4)), ((2, 3), (6,)), ((1, 1), ()), ((), (1, 1, 1))]
        for shape, target in cases:
            with self.subTest(shape=shape, target=target):
                right = rng.normal(size=shape)
                left = util.try_match_shape(right, target)
                self.assertEqual(left.shape, target)
                oracle = checks(IterationResult({"x": left}), IterationResult({"x": right}))
                self.assertTrue(oracle["x"])
                check = self.pair({"x": left}, {"x": right}, *RELAX, *EXACT)["checks"][0]
                self.assertEqual(check["actual"]["shape"], list(shape))
                if shape != target:
                    self.assertIn(check["alignment"]["shape_action"], ("transpose", "reshape"))
                    self.pair({"x": left}, {"x": right}, status=1)

    def test_failed_sample_is_in_reference_coordinates(self):
        observed = np.arange(6).reshape(3, 2)
        expected = observed.T.copy()
        expected[1, 2] += 1
        report = self.pair({"y": expected}, {"y/0": observed}, *AUTO, *RELAX, *EXACT, status=1)
        check = report["checks"][0]
        self.assertEqual(check["alignment"]["permutation"], [1, 0])
        self.assertEqual(check["stats"]["samples"][0]["index"], [1, 2])
        self.assertEqual(check["stats"]["mismatches"], 1)
        self.assertEqual(check["stats"]["samples"][0]["actual"], 5)
        bad = self.pair({"y": [1, 2, 3]}, {"y/0": [1, 2]}, *AUTO, *RELAX, status=1)["checks"][0]
        self.assertEqual(bad["status"], "shape_mismatch")
        self.assertIsNone(bad.get("stats"))

    def test_alignment_applies_before_each_comparison_strategy(self):
        source = np.array([[1, 3, 5], [9, 2, 4]])
        for args in [
            ["--metric", "cosine"],
            ["--metric", "l2"],
            ["--metric", "psnr"],
            ["--metric", "snr"],
            ["--check-error-stat", "median"],
            ["--top-k", "2"],
            ["--indices"],
        ]:
            self.pair({"scores": source}, {"outputs/SCORES": source.T}, *AUTO, *RELAX, *args)

    def test_strided_reduction_order_and_diagnostics_match_contiguous_inputs(self):
        # Cross multiple reduction leaves and a chunk boundary. Include
        # real residuals so mixed-up lanes cannot pass on zero error.
        rng = np.random.default_rng(6)
        raw = rng.standard_normal((1, 3, 45, 97))
        aligned = np.ascontiguousarray(raw.transpose(0, 2, 3, 1))
        expected = aligned + rng.normal(scale=0.03, size=aligned.shape)
        for args in [
            ["--metric", "l2", "--threshold", "0"],
            ["--metric", "cosine", "--threshold", "1"],
            ["--metric", "psnr", "--threshold", "200"],
            ["--metric", "snr", "--threshold", "200"],
            ["--check-error-stat", "mean", *EXACT],
            ["--check-error-stat", "median", *EXACT],
            ["--check-error-stat", "quantile", "--error-quantile", "0.7", *EXACT],
            ["--check-error-stat", "max", *EXACT],
            EXACT,
        ]:
            with self.subTest(args=args):
                dense = self.pair({"x": expected}, {"x": aligned}, *args, status=1)
                view = self.pair({"x": expected}, {"x": raw}, *RELAX, *args, status=1)
                for key in ("metric", "stats", "status"):
                    self.assertEqual(dense["checks"][0].get(key), view["checks"][0].get(key))

    def test_large_permutations_across_order_statistics_against_polygraphy(self):
        rng = np.random.default_rng(901)
        left, right = self.root / "ref.npz", self.root / "observed.npz"
        shape = (1, 149, 151, 3)
        reference = rng.uniform(-10, 10, shape)
        actual = reference + rng.normal(scale=0.05, size=shape)
        # A large cluster of almost equal errors exercises deeper bins.
        # The shape requires multiple passes over a noncontiguous view.
        for distribution in ("normal", "constant", "neighbors"):
            if distribution == "constant":
                reference.fill(1)
                actual.fill(3)
            elif distribution == "neighbors":
                actual[:, :, ::2] = np.nextafter(3.0, 4.0)
            np.savez(left, image=reference)
            np.savez(right, image=actual.transpose(0, 3, 1, 2))
            for mode, q in [("median", None), ("quantile", 0.01), ("quantile", 0.625)]:
                flags = [] if q is None else ["--error-quantile", str(q)]
                result = json.loads(
                    self.call(
                        left,
                        right,
                        *RELAX,
                        "--check-error-stat",
                        mode,
                        *flags,
                        *EXACT,
                        "--json",
                        status=1,
                    )
                )
                expected = SimpleCompareFunc(
                    check_error_stat=mode, error_quantile=q, atol=0.0, rtol=0.0
                )(IterationResult({"image": actual}), IterationResult({"image": reference}))
                check = result["checks"][0]
                self.assertEqual(check["alignment"]["permutation"], [0, 2, 3, 1])
                decision = check["stats"]["decision"]
                for channel in ("abs", "rel"):
                    self.assertEqual(
                        decision[f"{channel}_diff"],
                        getattr(expected["image"], f"{mode}_{channel}diff"),
                    )

    def test_runs_and_saved_verdicts(self):
        doc = {
            "runners": [
                {
                    "name": "baseline",
                    "iterations": [{"outputs": outputs({"r": [1, 2]})} for _ in range(2)],
                },
                {
                    "name": "test",
                    "iterations": [{"outputs": outputs({"r:0": [[1, 2]]})} for _ in range(2)],
                },
            ]
        }
        self.ref.write_text(json.dumps(doc))
        path = self.root / "scores.json"
        flags = [
            "--runs",
            self.ref,
            *AUTO,
            *RELAX,
            "--check-error-stat",
            "mean",
            "--check-average",
        ]
        result = json.loads(self.call(*flags, "--save-accuracy-results", path, "--json"))
        self.assertEqual(result["pairs"][0]["matched"], 2)
        self.call("check", "accuracy", path, "--check-error-stat", "mean")
        self.call("check", "accuracy", path, *RELAX, status=2)
        doc["runners"][1]["iterations"][1]["outputs"] = outputs({"r:1": [1, 2]})
        self.ref.write_text(json.dumps(doc))
        self.assertIn("same matched output", self.call(*flags, status=2))

    def test_invalid_or_ignored_options_are_errors(self):
        self.pair({"a": [1, 2], "b": [1]}, {"c": [1, 2], "b": [1]}, status=1)
        for args in [
            ["--match-output", "a", "b"],
            ["--match-output", "x", "c"],
            ["--match-output", "a", "x"],
            ["--match-output", "a", "c", "--match-output", "a", "c"],
            ["--match-output", "a", "c", *AUTO],
            ["--match-output", "a"],
            ["--match-outputs", "unknown"],
            [*AUTO, *AUTO],
        ]:
            self.call(self.ref, self.actual, *args, status=2)
        self.call("--validate", self.ref, *AUTO, status=2)
        self.call("--top-k", "1", self.ref, *RELAX, status=2)
