# SPDX-License-Identifier: Apache-2.0

"""Capture the exact inputs used by an ONNX Runtime session."""

import json
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx import TensorProto, helper
from polygraphy.backend.onnxrt import OnnxrtRunner
from polygraphy.comparator import Comparator
from polygraphy.json import load_json, save_json
from polygraphy.logger import G_LOGGER
from test_onnxrt import compare_rows, identities, session

import cli_support
from cli_support import invoke, invoke_polygraphy


def blob_files(path):
    return {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*.bin")}


class Capture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(tmp.name)
        self.model = self.work / "model.onnx"
        self.blobs = self.work / "blobs"
        self.inputs = self.work / "input.json"
        identities(self.model, [("x", TensorProto.FLOAT, [2])])

    def call(self, *args, status=0):
        result = invoke("run", self.model, "--threads", "1", *args)
        self.assertEqual(result.returncode, status, result.stderr + result.stdout)
        if status == 2:
            self.assertIn("error:", result.stderr)
            self.assertFalse(result.stdout)
        return result

    def test_generated_script_replays_live_models_and_writes_only_on_execution(self):
        args = [
            self.model,
            "--iterations",
            "3",
            "--seed",
            "17",
            "--stream",
            "--validate",
            "--compare",
            "simple",
            "l2",
            "--json",
        ]
        expected = self.call(*args)
        script = self.work / "live.py"
        self.call(*args, "--save-input-blob", self.blobs, "--gen", script)
        module = runpy.run_path(str(script))
        self.assertFalse(self.blobs.exists())
        result = module["run"](cli_support.CLI, cwd=self.work, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, expected.stdout)
        self.assertEqual(len(blob_files(self.blobs)), 3)
        repeated = module["run"](cli_support.CLI, cwd=self.work, capture_output=True)
        self.assertEqual(repeated.returncode, 2)
        self.assertIn("already exists", repeated.stderr)

    def test_plots_keep_the_same_names_and_values_across_runner_modes(self):
        expected = None
        for i, mode in enumerate([[], ["--stream"], ["--use-subprocess"]]):
            root = self.work / f"plots-{i}"
            plots = ["--save-heatmaps", root, "--save-error-metrics-plot", root]
            args = [
                self.model,
                "--name",
                "a",
                "--name",
                "b",
                "--iters",
                "3",
                *mode,
                "--validate",
                "--compare",
                "simple",
                "l2",
                "--json",
            ]
            self.call(*args, *plots, "--gen-script", self.work / f"run-{i}.py")
            self.assertFalse(root.exists())
            baseline = self.call(*args)
            actual = self.call(*args, *plots)
            self.assertEqual(actual.stdout, baseline.stdout)
            files = {p.name: p.read_bytes() for p in root.glob("*.svg")}
            self.assertEqual(len(files), 6)
            if expected is not None:
                self.assertEqual(files, expected)
            expected = files
        self.call(
            self.model, "--save-heatmaps", self.inputs, "--save-inputs", self.inputs, status=2
        )
        self.assertFalse(self.inputs.exists())

    def test_named_value_ranges_replay_the_same_inputs_as_the_upstream_cli(self):
        identities(
            self.model, [("x:0", TensorProto.FLOAT, [89]), ("ids", TensorProto.INT32, [9])]
        )
        options = [
            "--iters",
            "3",
            "--seed",
            "700",
            "--val-range",
            "[0,7]",
            "x:0:[-3.5,2.25]",
            "--data-loader-backend-module",
            "numpy",
        ]
        oracle = self.work / "polygraphy.json"
        invoke_polygraphy(
            "run",
            self.model,
            "--onnxrt",
            *options,
            "--save-inputs",
            oracle,
            "--sequential-runners",
            check=True,
        )
        expected = load_json(str(oracle))
        for i, flags in enumerate(([], ["--stream"], ["--use-subprocess"])):
            target = self.work / f"inputs-{i}"
            self.call(self.model, *options, *flags, "--save-inputs", target, "--polygraphy")
            actual = [load_json(str(path)) for path in sorted(target.iterdir())]
            compare_rows(self, actual, expected)

    def test_raw_data_matches_numpy_and_polygraphy_for_both_runner_modes(self):
        data = {
            "scores:0": np.array([[-3.5, 0], [1.25, -0.0]], dtype=np.float32),
            "标量": np.array(-2.25, dtype=np.float64),
            "empty": np.empty((0, 8), dtype=np.float32),
            "mask": np.array([True, False, True]),
            "half": np.array([-0.25, 1.5], dtype=np.float16),
            "i8": np.array([-128, 127], dtype=np.int8),
            "u8": np.array([255, 0], dtype=np.uint8),
            "i16": np.array([-32768, 32767], dtype=np.int16),
            "u16": np.array([0, 65535], dtype=np.uint16),
            "i32": np.array([-17, 42], dtype=np.int32),
            "u32": np.array([0, 2**32 - 1], dtype=np.uint32),
            "i64": np.array([-12345678901], dtype=np.int64),
            "u64": np.array([12345678901], dtype=np.uint64),
        }
        specs = [
            (name, helper.np_dtype_to_tensor_dtype(a.dtype), a.shape)
            for name, a in data.items()
        ]
        identities(self.model, specs)
        feeds = [data, {**data, "标量": np.array(0.25, dtype=np.float64)}]
        save_json(feeds, str(self.inputs))
        expected = {
            f"{i:010}/{name}.bin": arr.tobytes(order="C")
            for i, feed in enumerate(feeds)
            for name, arr in feed.items()
        }
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                oracle = self.work / f"oracle-{streaming}"
                runner = OnnxrtRunner(session(self.model), name="ref")
                runs = Comparator.run(
                    [runner], feeds, streaming=streaming, save_input_blob_path=str(oracle)
                )
                if streaming:
                    list(runs)
                self.assertEqual(blob_files(oracle), expected)
                dest = self.work / f"native-{streaming}"
                flags = (
                    ["--stream"] if streaming else ["--sequential-runners", "--warm-up", "2"]
                )
                self.call("--load-inputs", self.inputs, "--save-input-blob", dest, *flags)
                self.assertEqual(blob_files(dest), expected)
                self.assertEqual({p.name for p in dest.iterdir()}, {"0000000000", "0000000001"})

    def test_load_multiple_sources_and_capture_raw_feeds_next_to_ranked_results(self):
        feeds = [{"x": np.array([n, 10], dtype=np.float32)} for n in (2, 7, 9)]
        save_json(feeds[:1], str(self.inputs))
        parts = self.work / "parts"
        parts.mkdir()
        for i, feed in enumerate(feeds[1:]):
            save_json(feed, str(parts / f"{i}.json"))
        saved = self.work / "inputs"
        outputs = self.work / "outputs"
        result = self.call(
            "--load-input-data",
            self.inputs,
            parts,
            "--save-inputs",
            saved,
            "--save-results",
            outputs,
            "--polygraphy",
            "--save-input-blob",
            self.blobs,
            "--postprocess",
            "top-1",
            "--json",
        )
        rows = json.loads(result.stdout)["runners"][0]["iterations"]
        self.assertEqual([r["outputs"]["tensors"][0]["data"] for r in rows], [[1]] * 3)
        compare_rows(self, [load_json(str(p)) for p in sorted(saved.iterdir())], feeds)
        for i, feed in enumerate(feeds):
            original = load_json(str(outputs / f"{i:010}.json"))["onnxrt-0"][0]
            np.testing.assert_array_equal(original["x_out"], feed["x"])
            raw = self.blobs / f"{i:010}" / "x.bin"
            self.assertEqual(raw.read_bytes(), feed["x"].tobytes())
        replay = self.call(
            "--load-inputs", saved, "--load-outputs", outputs, "--stream", "--json"
        )
        self.assertTrue(json.loads(replay.stdout)["passed"])

    def test_default_directory_and_generated_inputs_do_not_include_warmup(self):
        cwd = self.work / "new"
        cwd.mkdir()
        args = [
            cli_support.CLI,
            "run",
            self.model,
            "--threads",
            "1",
            "--warm-up",
            "3",
            "--iterations",
            "2",
            "--save-input-blob",
            "--save-inputs",
            "sample.json",
            "--polygraphy",
        ]
        result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        feeds = load_json(str(cwd / "sample.json"))
        self.assertEqual(
            blob_files(cwd), {f"{i:010}/x.bin": f["x"].tobytes() for i, f in enumerate(feeds)}
        )
        self.assertEqual(len(feeds), 2)
        old = blob_files(cwd)
        self.call("--save-input-blob", cwd, status=2)
        self.assertEqual(blob_files(cwd), old)

    def test_invalid_paths_are_rejected_without_overwrite_or_escape(self):
        for name in ("../outside", "/outside", "nested/child", r"..\outside", ".", ".."):
            with self.subTest(name=name):
                identities(
                    self.model, [("ok", TensorProto.FLOAT, [1]), (name, TensorProto.FLOAT, [1])]
                )
                result = self.call("--save-input-blob", self.blobs, status=2)
                self.assertIn("filename", result.stderr)
                self.assertFalse(self.blobs.exists())
        self.assertFalse((self.work / "outside.bin").exists())

    def test_paths_do_not_overlap_or_follow_existing_directory_links(self):
        self.blobs.mkdir()
        dest = self.work / "other"
        dest.mkdir()
        (self.blobs / "0000000000").symlink_to(dest, target_is_directory=True)
        link = self.work / "link"
        link.symlink_to(dest, target_is_directory=True)
        save_json([{"x": np.ones(2, dtype=np.float32)}], str(self.inputs))
        old = self.inputs.read_bytes()
        for flags in (
            ["--save-input-blob", self.blobs],
            ["--save-input-blob", link],
            ["--save-input-blob", self.inputs],
            ["--load-inputs", self.inputs, "--save-input-blob", self.work],
            ["--save-input-blob", dest, "--save-inputs", dest / ".." / "other"],
            ["--save-inputs", dest, "--save-outputs", dest / "inside"],
            ["--save-input-blob", dest, "--save-outputs", dest / "0000000000"],
            ["--save-input-blob", dest, "--save-inputs", dest.parent / "bad.txt"],
            ["--save-input-blob", dest, "--save-input-blob", self.work / "new"],
            ["--stream", "--sequential-runners", "--save-input-blob", dest],
            ["--load-inputs", "--save-input-blob", dest],
        ):
            with self.subTest(flags=flags):
                self.call(*flags, status=2)
                self.assertEqual(list(dest.iterdir()), [])
                self.assertEqual(old, self.inputs.read_bytes())
        self.call("--load-inputs", self.inputs, "--save-input-blob", self.work / "input.json-2")
        self.assertTrue((self.work / "input.json-2/0000000000/x.bin").is_file())

    def test_stream_stops_saving_at_first_failing_sample(self):
        feeds = [{"x": np.array([n, 0], dtype=np.float32)} for n in (1, 2, 3)]
        save_json(feeds, str(self.inputs))
        golden = self.work / "golden.json"
        self.call("--load-inputs", self.inputs, "--save-outputs", golden)
        feeds[1]["x"][0] += 4
        save_json(feeds, str(self.inputs))
        result = self.call(
            "--load-inputs",
            self.inputs,
            "--load-outputs",
            golden,
            "--stream",
            "--validate",
            "--compare",
            "simple",
            "--fail-fast",
            "--json",
            "--save-input-blob",
            self.blobs,
            status=1,
        )
        self.assertTrue(json.loads(result.stdout)["stopped_early"])
        self.assertEqual(
            blob_files(self.blobs),
            {f"{i:010}/x.bin": f["x"].tobytes() for i, f in enumerate(feeds[:2])},
        )
