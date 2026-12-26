# SPDX-License-Identifier: Apache-2.0
"""Compare individual, batched, cached and streamed images against Polygraphy."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from lpips_support import oracle, prepare
from onnx import TensorProto, helper
from polygraphy.comparator import (
    AccuracyResults,
    Comparator,
    IterationResult,
    LpipsThreshold,
    RunResults,
)
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke


def make_model(path, op):
    def port(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, 64, 64])

    node = helper.make_node(op, ["x"], ["image"])
    graph = helper.make_graph([node], op, [port("x")], [port("image")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.save(model, path)


class Perceptual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.model = Path(directory.name, "alex.onnx")
        subprocess.run(
            [sys.executable, EXAMPLES / "perceptual/prepare.py", "-o", cls.model],
            check=True,
            timeout=120,
        )
        cls.compare = oracle()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("MTC_LPIPS_MODEL", None)
        self.rng = np.random.default_rng(223)
        self.flags = ("--metric", "lpips", "--lpips-model", self.model)

    def report(self, *args, status=None):
        result = invoke(*args, "--json")
        self.assertIn(result.returncode, [0, 1], result.stderr)
        if status is not None:
            self.assertEqual(result.returncode, status, result.stdout[:500])
        doc = json.loads(result.stdout, parse_constant=self.fail)
        self.assertEqual(result.returncode, int(not doc["passed"]))
        return doc

    def test_shapes_ranges_channels_and_thresholds(self):
        left, right = {}, {}
        for name, shape in [
            ("min", (3, 31, 31)),
            ("rgb", (47, 63, 3)),
            ("mono", (1, 61, 73)),
            ("gray_batch", (2, 61, 73, 1)),
            ("two", (2, 2, 39, 57)),
            ("extra", (4, 41, 59)),
            ("many", (3, 48, 55, 3)),
        ]:
            for side in (left, right):
                if name in {"min", "gray_batch"}:
                    value = self.rng.integers(0, 256, size=shape, dtype=np.uint8)
                elif name == "rgb":
                    value = self.rng.random(shape)
                elif name == "mono":
                    value = self.rng.random(shape).astype(np.float16)
                elif name == "many":
                    value = self.rng.uniform(-2, 2, shape).astype(np.float32)
                else:
                    value = self.rng.uniform(-1, 1, shape).astype(np.float32)
                side[name] = value
        left["same"] = right["same"] = right["rgb"]
        paths = [self.work / "left.npz", self.work / "right.npz"]
        np.savez(paths[0], **left)
        np.savez(paths[1], **dict(reversed(list(right.items()))))
        actual = self.report(*paths, *self.flags)
        expected = self.compare(IterationResult(left), IterationResult(right))
        self.assertEqual(list(expected), list(left))
        self.assertEqual([c["name"] for c in actual["checks"]], list(left))
        for check in actual["checks"]:
            name = check["name"]
            with self.subTest(output=name):
                score = check["metric"]
                self.assertEqual(score["metric"], "lpips")
                self.assertEqual(score["threshold"], 0.1)
                self.assertAlmostEqual(score["value"], expected[name].lpips, delta=5e-7)
                self.assertEqual(score["passed"], bool(expected[name]))
        self.assertEqual(actual["checks"][-1]["metric"]["value"], 0)
        first = actual["checks"][0]["metric"]["value"]
        for bound, status in [(first, 0), (np.nextafter(first, 0), 1)]:
            self.report(
                *paths,
                *self.flags,
                "--threshold",
                "10",
                "--threshold-for",
                "min",
                str(bound),
                status=status,
            )

    def test_match_image_name_and_layout_before_scoring(self):
        reference = self.rng.uniform(-1, 1, (2, 41, 53, 3)).astype(np.float32)
        actual = reference.copy()
        actual[:, 3:19, 6:24, :] *= -1
        left, right = self.work / "left.npz", self.work / "right.npz"
        np.savez(left, image=reference)
        np.savez(right, generated=actual.transpose(0, 3, 1, 2))
        options = ["--match-output", "image", "generated"]
        mismatch = self.report(left, right, *options, *self.flags, status=1)
        self.assertEqual(mismatch["checks"][0]["status"], "shape_mismatch")
        aligned = self.report(left, right, *options, *self.flags, "--no-shape-check")
        check = aligned["checks"][0]
        self.assertEqual(check["alignment"]["permutation"], [0, 2, 3, 1])
        expected = self.compare(
            IterationResult({"image": reference}), IterationResult({"image": actual})
        )
        self.assertAlmostEqual(check["metric"]["value"], expected["image"].lpips, delta=5e-7)

    def test_average_saved_scores_and_model_free_recheck(self):
        baseline = self.rng.random((1, 3, 64, 64), dtype=np.float32)
        runs = RunResults()
        original = {"image": baseline}
        changed = {"image": 1 - baseline}
        runs.add([original, original], runner_name="A")
        runs.add([original, changed], runner_name="B")
        source = self.work / "runs.json"
        runs.save(str(source))
        expected = Comparator.compare_accuracy(
            runs, compare_func=self.compare, check_average=True
        )
        output = self.work / "scores.json"
        actual = self.report(
            "--runs", source, *self.flags, "--check-average", "--save-accuracy-results", output
        )
        self.assertEqual(actual["passed"], bool(expected))
        (loaded,) = AccuracyResults.load(str(output))
        pair = ("A", "B")
        for a, b in zip(loaded[pair], expected[0][pair], strict=True):
            self.assertAlmostEqual(a["image"].lpips, b["image"].lpips, delta=5e-7)
        loaded.reevaluate({"": LpipsThreshold(0)}, aggregation="per_sample")
        os.environ.update(MTC_LPIPS_MODEL="missing.onnx", MTC_ONNXRUNTIME_LIBRARY="missing.so")
        recheck = self.report(
            "check",
            "accuracy",
            output,
            "--metric",
            "lpips",
            "--threshold",
            "0",
            "--per-sample",
            status=1,
        )
        self.assertEqual(recheck["passed"], bool(loaded))
        self.assertEqual(recheck["pairs"][0]["matched"], 1)
        saved = self.work / "upstream.json"
        expected.save(str(saved))
        self.assertEqual(self.report("check", "accuracy", saved)["passed"], bool(expected))

    def test_lpips_and_l2_share_outputs_and_recheck_without_model(self):
        images = self.rng.random((2, 1, 3, 64, 64), dtype=np.float32)
        runs = RunResults()
        runs.add([{"image": img} for img in images], runner_name="cpu")
        runs.add([{"image": 1 - img} for img in images], runner_name="gpu")
        source = self.work / "runs.json"
        runs.save(str(source))
        scores = self.work / "scores.json"
        flags = ["--compare", "perceptual_metrics", "l2", "--l2-threshold", "1000"]
        actual = self.report(
            "--runs",
            source,
            *flags,
            "--lpips-model",
            self.model,
            "--lpips-threshold",
            "0",
            "--save-accuracy-results",
            scores,
            status=1,
        )
        self.assertEqual([r["passed"] for r in actual["comparisons"]], [False, True])
        single = self.report("--runs", source, *self.flags, "--threshold", "0")
        self.assertEqual(actual["comparisons"][0], single)
        self.assertEqual(len(AccuracyResults.load(str(scores))), 2)
        os.environ.update(MTC_LPIPS_MODEL="missing.onnx", MTC_ONNXRUNTIME_LIBRARY="missing.so")
        updated = self.report(
            "check",
            "accuracy",
            scores,
            *flags,
            "--lpips-tolerance",
            "0",
            "image:10",
            status=0,
        )
        self.assertTrue(updated["passed"])

    def test_run_cached_and_streamed(self):
        paths = [self.work / "first.onnx", self.work / "second.onnx"]
        make_model(paths[0], "Identity")
        make_model(paths[1], "Neg")
        os.environ["MTC_LPIPS_MODEL"] = str(self.model)
        args = ("run", *paths, "--iterations", "3", "--metric", "lpips", "--threshold", "0")
        cached = self.report(*args, status=1)
        streamed = self.report(*args, "--stream", status=1)
        self.assertEqual(cached["pairs"], streamed["pairs"])
        self.assertEqual(cached["pairs"][0]["mismatched"], 3)
        self.report("run", paths[0], paths[0], *self.flags, "--threshold", "0", status=0)

    def test_invalid_inputs_do_not_turn_into_skipped_passes(self):
        paths = [self.work / "a.npy", self.work / "b.npy"]
        x = self.rng.random((3, 32, 32))
        for shape in [(32, 32), (1, 1, 3, 32, 32), (0, 3, 32, 32), (1, 30, 31), (32, 32, 0)]:
            np.save(paths[0], np.zeros(shape))
            self.assertEqual(invoke(paths[0], paths[0], *self.flags).returncode, 2)
        np.save(paths[0], x)
        for invalid in [np.nan, np.inf, -np.inf, 1e60]:
            other = x.copy()
            other[-1, -1, -1] = invalid
            np.save(paths[1], other)
            result = invoke(*paths, *self.flags)
            self.assertEqual(result.returncode, 2)
            self.assertIn("finite", result.stderr)
        wrong = self.work / "wrong.onnx"
        make_model(wrong, "Relu")
        for flags in [
            ("--metric", "lpips"),
            ("--lpips-model", self.model),
            ("--metric", "lpips", "--lpips-model", wrong),
            ("--metric", "lpips", "--lpips-model", "missing.onnx"),
            (*self.flags, "--lpips-model", self.model),
            (*self.flags, "--threshold", "-0.001"),
            (*self.flags, "--threshold-for", "unknown", "0"),
        ]:
            self.assertEqual(invoke(paths[0], paths[0], *flags).returncode, 2)
        np.save(paths[1], x[0:1])
        mismatch = self.report(*paths, "--metric", "lpips", "--lpips-model", wrong, status=1)
        self.assertEqual(mismatch["checks"][0]["status"], "shape_mismatch")

    def test_checkpoint_pins_reject_edits_before_loading(self):
        wrong = self.work / "untrusted.pth"
        wrong.write_bytes(b"malformed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            prepare.backbone(wrong, download=True)
        with self.assertRaisesRegex(FileNotFoundError, "--download"):
            prepare.backbone(self.work / "missing.pth", download=False)
