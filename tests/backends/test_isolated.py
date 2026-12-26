# SPDX-License-Identifier: Apache-2.0
"""Exercise process boundaries, replay and cleanup with real CPU sessions."""

import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from onnx import TensorProto
from polygraphy.json import load_json, save_json
from polygraphy.logger import G_LOGGER
from test_onnxrt import compare_rows, identities

from cli_support import invoke

# Comparator.run uses local callables. Select fork in a dedicated interpreter
# so Python 3.14's default forkserver and the test suite's threads are irrelevant.
ORACLE = """
import multiprocessing, sys
multiprocessing.set_start_method("fork")
from polygraphy.backend.onnxrt import OnnxrtRunner
from polygraphy.comparator import Comparator
from polygraphy.json import load_json
from test_onnxrt import session
runners = [OnnxrtRunner(lambda: session(sys.argv[1]), name=n) for n in ("left", "right")]
results = Comparator.run(runners, load_json(sys.argv[2]), warm_up=2, use_subprocess=True,
                         subprocess_timeout=10, subprocess_polling_interval=1)
results.save(sys.argv[3])
"""


class Isolated(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(tmp.name)
        self.model = self.work / "模型 with spaces.onnx"
        self.scratch = self.work / "scratch"
        self.scratch.mkdir()
        self.unrelated = self.scratch / "mtc-run-existing"
        self.unrelated.mkdir()
        (self.unrelated / "keep").write_text("unchanged")
        self.enterContext(patch.dict(os.environ, TMPDIR=str(self.scratch)))
        self.inputs = self.work / "feeds.json"
        self.outputs = self.work / "outputs.json"
        self.blobs = self.work / "blobs"
        identities(self.model, [("x", TensorProto.FLOAT, [2])])

    def call(self, *args, status=0):
        result = invoke(
            "run", self.model, "--threads", "1", *args, "--use-subprocess", "--json"
        )
        self.assertEqual(result.returncode, status, result.stderr + result.stdout)
        # Some runtime libraries leave their own files in TMPDIR.
        self.assertEqual(list(self.scratch.glob("mtc-run*")), [self.unrelated])
        self.assertEqual((self.unrelated / "keep").read_text(), "unchanged")
        if status == 2:
            self.assertFalse(result.stdout)
            return result.stderr
        return json.loads(result.stdout)

    def test_names_provider_indices_generated_feeds_and_postprocessing(self):
        args = [
            "--provider",
            "cpu",
            "--provider",
            "CPUExecutionProvider",
            "--name",
            "ref",
            "--name",
            "candidate",
            "--seed",
            "137",
            "--iterations",
            "3",
            "--warm-up",
            "2",
            "--sequential-runners",
            "--postprocess",
            "top-1",
            "--validate",
            "--compare",
            "simple",
            "l2",
        ]
        result = self.call(
            *args,
            "--save-inputs",
            self.inputs,
            "--save-outputs",
            self.outputs,
            "--save-input-blob",
            self.blobs,
            "--polygraphy",
        )
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["validation"]["checks"]), 6)
        self.assertEqual(self.call(*args), result)
        self.assertEqual(self.call(*args, "--subprocess-timeout", "30"), result)
        normal = invoke("run", self.model, "--threads", "1", *args, "--json")
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertEqual(json.loads(normal.stdout), result)
        feeds = load_json(str(self.inputs))
        runs = load_json(str(self.outputs))
        self.assertEqual(len(feeds), 3)
        self.assertEqual(list(runs.keys()), ["ref", "candidate"])
        for name in runs.keys():
            compare_rows(self, runs[name], [{"x_out": row["x"]} for row in feeds])
            self.assertTrue(all(row.runtime is not None for row in runs[name]))
        for i, row in enumerate(feeds):
            blob = self.blobs / f"{i:010}" / "x.bin"
            self.assertEqual(blob.read_bytes(), row["x"].tobytes())
        self.assertEqual(len(list(self.blobs.iterdir())), 3)

    @unittest.skipUnless(
        "fork" in multiprocessing.get_all_start_methods(), "Polygraphy requires fork"
    )
    def test_matches_polygraphy_subprocess_on_shared_samples(self):
        feeds = [{"x": np.array([n, -0.0], np.float32)} for n in (2.25, -1.5, 0.25)]
        save_json(feeds, str(self.inputs))
        oracle = self.work / "oracle.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        process = subprocess.run(
            [sys.executable, "-c", ORACLE, self.model, self.inputs, oracle],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(process.returncode, 0, process.stderr + process.stdout)
        report = self.call(
            self.model,
            "--name",
            "left",
            "--name",
            "right",
            "--load-inputs",
            self.inputs,
            "--warm-up",
            "2",
            "--save-outputs",
            self.outputs,
            "--polygraphy",
        )
        self.assertEqual(report["pairs"][0]["matched"], 3)
        expected, actual = load_json(str(oracle)), load_json(str(self.outputs))
        for name in ("left", "right"):
            compare_rows(self, actual[name], expected[name])

    def test_raw_single_document_and_saved_reference_replay(self):
        feeds = [{"x": np.array([n, 0], np.float32)} for n in (1, 2, 3)]
        save_json(feeds, str(self.inputs))
        data = self.call(
            "--name",
            "golden",
            "--load-inputs",
            self.inputs,
            "--save-outputs",
            self.outputs,
            "--onnx-outputs",
            "*",
        )
        self.assertEqual(data, json.loads(self.outputs.read_text()))
        self.assertEqual(len(data["runners"][0]["iterations"]), 3)
        args = ["--load-inputs", self.inputs, "--load-outputs", self.outputs]
        self.assertTrue(self.call(*args)["passed"])
        feeds[1]["x"][1] = -10
        save_json(feeds, str(self.inputs))
        result = self.call(*args, "--fail-fast", status=1)
        self.assertTrue(result["stopped_early"])
        self.assertEqual(result["pairs"][0]["mismatched"], 1)
        saved = self.work / "live"
        self.call(*args, "--save-outputs", saved, status=1)
        self.assertEqual(len(list(saved.iterdir())), 3)
        for path in saved.iterdir():
            self.assertEqual(len(json.loads(path.read_text())["runners"]), 1)

    def test_nonfinite_values_survive_worker_replay(self):
        values = [np.nan, np.inf, -np.inf]
        save_json([{"x": np.array([v, 1], np.float32)} for v in values], str(self.inputs))
        args = [self.model, "--load-inputs", self.inputs, "--validate", "--compare", "simple"]
        result = self.call(*args, status=1)
        normal = invoke("run", self.model, "--threads", "1", *args, "--json")
        self.assertEqual(normal.returncode, 1, normal.stderr)
        self.assertEqual(json.loads(normal.stdout), result)
        self.assertFalse(result["validation"]["passed"])
        self.assertFalse(result["accuracy"]["passed"])

    def test_worker_failure_never_publishes_partial_captures(self):
        invalid = self.work / "broken.onnx"
        invalid.write_bytes(b"not an onnx graph")
        error = self.call(
            invalid,
            "--iterations",
            "2",
            "--save-inputs",
            self.inputs,
            "--save-outputs",
            self.outputs,
            "--save-input-blob",
            self.blobs,
            status=2,
        )
        self.assertIn("runner 1 (onnxrt)", error)
        self.assertIn("broken.onnx", error)
        for path in (self.inputs, self.outputs, self.blobs):
            self.assertFalse(path.exists())

    def test_incompatible_modes_and_invalid_input(self):
        self.assertIn("--use-subprocess", self.call("--stream", status=2))
        self.outputs.write_text("{}")
        bad = invoke("run", "--load-outputs", self.outputs, "--use-subprocess")
        self.assertEqual(bad.returncode, 2)
        self.assertIn("--use-subprocess", bad.stderr)
        self.inputs.write_text("[")
        self.assertIn("runner 0 (onnxrt)", self.call("--load-inputs", self.inputs, status=2))

    def test_timeout_requires_an_isolated_runner_and_a_positive_duration(self):
        plain = invoke("run", self.model, "--subprocess-timeout", "1")
        self.assertEqual(plain.returncode, 2)
        self.assertIn("--use-subprocess", plain.stderr)
        for seconds in ("-1", "0", "2147484", "1.5", "not-a-number"):
            self.assertIn(
                "--subprocess-timeout", self.call("--subprocess-timeout", seconds, status=2)
            )
        self.assertIn(
            "duplicate",
            self.call("--subprocess-timeout", "1", "--subprocess-timeout", "1", status=2),
        )

    @unittest.skipUnless(sys.platform == "linux", "Linux FIFO model load")
    def test_timeout_interrupts_a_blocked_model_load_and_cleans_the_workspace(self):
        blocked = self.work / "wait.onnx"
        os.mkfifo(blocked)
        error = self.call(
            blocked, "--subprocess-timeout", "1", "--save-outputs", self.outputs, status=2
        )
        self.assertIn("runner 1 (onnxrt) timed out after 1s", error)
        self.assertFalse(self.outputs.exists())
